classdef mlpnet < handle
    % Multilayer perceptron (MLP) neural network

    properties
        sz; % layer sizes, including input and output layers
        nh; % number of hidden layers (can be 0)
        np; % total number of parameters (biases and weights)
        f = @(x) tanh(x); % activation function
        df = @(x) 1 - tanh(x).^2; % derivative of the activation function
        Y; % outputs for each layer
        B; % biases
        W; % weights
        gB; % gradient of the loss function w.r.t. the biases
        gW; % gradient of the loss function w.r.t. the weights
        eta = 1e-3; % SGD's learning rate
        itermax = 1000; % LM's maximum number of iterations.
        tol = 1e-2; % LM's relative termination tolerance
        rho = 1e-3; % LM's initial damping factor
        mu = 2; % LM's damping adjustment factor (must be >= 1)
        solver = 'normal'; % LM's linear solver: 'normal' or 'robust'
    end

    methods
        function net = mlpnet(sz)
            % Create an MLP neural network with the layer sizes specified
            % in the array sz = [n_in, n_1, n_2, ..., n_nh, n_out], where
            % n_in is the number of inputs, n_out is the number of outputs
            % and n_i is the number of neurons in the i-th hidden layer,
            % where 1 <= i <= nh.
            net.sz = sz;
            net.nh = length(sz) - 2;
            net.np = dot(sz(2:end), 1 + sz(1:end-1));
            net.Y = cell(1,net.nh+1);
            net.B = cell(1,net.nh+1);
            net.W = cell(1,net.nh+1);
            net.gB = cell(1,net.nh+1);
            net.gW = cell(1,net.nh+1);
            for k = 1:net.nh+1
                net.Y{k} = zeros(1,net.sz(k+1));
                net.B{k} = zeros(1,net.sz(k+1));
                net.W{k} = randn(net.sz(k),net.sz(k+1))/net.sz(k);
                net.gB{k} = zeros(1,net.sz(k+1));
                net.gW{k} = zeros(net.sz(k),net.sz(k+1));
            end
        end

        function y = eval(net,x)
            % Evaluate the network at x and update Y. Return the network
            % output.
            net.Y{1} = x(:).'*net.W{1} + net.B{1};
            for k = 2:net.nh+1
                net.Y{k} = net.f(net.Y{k-1})*net.W{k} + net.B{k};
            end
            y = net.Y{end};
        end

        function loss = update_sgd(net,x,y)
            % Compute the gradient of the loss function w.r.t. the network
            % parameters by backpropagation at (x, y), then update W and B
            % by stochastic gradient descent (SGD). Return the loss value
            % computed before the update. The function also updates gB, gW
            % and Y by evaluating the network at x.
            t = net.eval(x) - y(:).';
            loss = 0.5*(t*t');
            for k = net.nh+1:-1:2
                net.gB{k} = t;
                net.gW{k} = t.*net.f(net.Y{k-1}).';
                t = (t*net.W{k}.').*net.df(net.Y{k-1});
            end
            net.gB{1} = t;
            net.gW{1} = t.*x(:);
            for k = 1:net.nh+1
                net.B{k} = net.B{k} - net.eta*net.gB{k};
                net.W{k} = net.W{k} - net.eta*net.gW{k};
            end
        end

        function [P,loss] = update_ekf(net,x,y,P,Q,R)
            % Update W and B by extended Kalman filter (EKF) based on the
            % new observation (x, y) and return the loss value computed
            % before the update. P, Q and R are the covariance matrices
            % associatrd with the parameter estimates, the process noise
            % and the measurement noise, respectively. P and Q are np-by-np
            % matrices, where np is the total number of network parameters,
            % whereas R is an m-by-m matrix, where m is the number of
            % network outputs. The function also updates Y by evaluating
            % the network at x.
            C = get_jacobian_wrt_parameters(net,x(:).');
            e = y(:).' - net.Y{end};
            loss = 0.5*(e*e');
            L = P*C'/(C*P*C' + R);
            P = P + Q - L*C*P;
            P = 0.5*(P + P');
            correct_parameters(net,L*e.');
        end

        function J = jacobian(net,x)
            % Return the Jacobian matrix of the network output with respect
            % to the input x. The function also updates Y by evaluating the
            % network at x.
            net.eval(x);
            if net.nh > 0
                J = zeros(net.sz(end),net.sz(1));
                for out = 1:net.sz(end)
                    t = (net.W{net.nh+1}(:,out).').*net.df(net.Y{net.nh});
                    for k = net.nh:-1:2
                        t = (t*net.W{k}.').*net.df(net.Y{k-1});
                    end
                    J(out,:) = t*net.W{1}.';
                end
            else
                J = net.W{1}.';
            end
        end

        function [iter,r_norm] = train_lm(net,X,Y)
            % Train the MLP neural network by Levenberg-Marquardt (LM)
            % algorithm. X and Y are the arrays of training inputs and
            % outputs, respectively: each row must correspond to one
            % observation. The function returns the number of iterations
            % taken and the norm of the residual vector.
            m = net.sz(end);
            n = size(Y,1);
            r_norm = Inf;
            rho_sr = sqrt(net.rho*net.mu);
            mu_sr = sqrt(net.mu);
            r = zeros(m,n);
            for iter = 1:net.itermax
                r_norm_ = r_norm;
                for obs = 1:n
                    r(:,obs) = (Y(obs,:) - net.eval(X(obs,:))).';
                end
                r_norm = norm(r(:));
                if net.mu > 1 && r_norm > r_norm_
                    rho_sr = rho_sr*net.mu;
                    correct_parameters(net,-dp);
                    r = r_;
                    r_norm = r_norm_;
                else
                    rho_sr = rho_sr/mu_sr;
                    r_ = r;
                    J = get_jacobian_wrt_parameters(net,X);
                    g = J'*r(:);
                    if norm(g) < net.tol*(1 + norm(J,'fro'))
                        return
                    end
                end
                switch net.solver
                    case 'normal'
                        A = J'*J + rho_sr^2*eye(net.np);
                        b = g;
                    case 'robust'
                        A = [J; rho_sr*eye(net.np)];
                        b = [r(:); zeros(net.np,1)];
                end
                dp = A\b;
                correct_parameters(net,dp);
            end
        end
    end

    methods (Access = private)
        function J = get_jacobian_wrt_parameters(net,X)
            % Return the Jacobian matrix containing the partial derivatives
            % of network outputs with respect to its parameters.
            m = net.sz(end);
            n = size(X,1);
            J = zeros(m*n,net.np);
            row = 0;
            for obs = 1:n
                net.eval(X(obs,:));
                for out = 1:m
                    row = row + 1;
                    col = 0;
                    t = (0:m-1) == mod(row-1,m);
                    for k = net.nh+1:-1:2
                        col = col(end)+1:col(end)+numel(net.B{k});
                        J(row,col) = t;
                        col = col(end)+1:col(end)+numel(net.W{k});
                        tmp = t.*net.f(net.Y{k-1}).';
                        J(row,col) = tmp(:).';
                        t = (t*net.W{k}.').*net.df(net.Y{k-1});
                    end
                    col = col(end)+1:col(end)+numel(net.B{1});
                    J(row,col) = t;
                    col = col(end)+1:col(end)+numel(net.W{1});
                    tmp = t.*X(obs,:).';
                    J(row,col) = tmp(:).';
                end
            end
        end

        function correct_parameters(net,dp)
            % Apply the corrections dp to the network parameters.
            row = 0;
            for k = net.nh+1:-1:1
                row = row(end)+1:row(end)+numel(net.B{k});
                net.B{k} = net.B{k} + reshape(dp(row),size(net.B{k}));
                row = row(end)+1:row(end)+numel(net.W{k});
                net.W{k} = net.W{k} + reshape(dp(row),size(net.W{k}));
            end
        end
    end
end
