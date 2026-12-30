clear
close all
clc

%% Generate the dataset
xt = linspace(-5,5,25);
yt = 5*sin(xt) + randn(size(xt));

%% Define the scaling factors
x_scale = 1/max(abs(xt));
y_scale = 1/max(abs(yt));

%% Create the network
net = mlpnet([1,8,7,6,1]);
switch 0
    case 1 % ReLU
        net.f = @(x) max(0,x);
        net.df = @(x) x>0;
    case 2 % Softplus
        net.f = @(x) log(1+exp(x));
        net.df = @(x) 1./(1+exp(-x));
    case 3 % Softsign
        net.f = @(x) x./(1+abs(x));
        net.df = @(x) 1./(1+abs(x)).^2;
    case 4 % Sinusoid
        net.f = @(x) sin(x);
        net.df = @(x) cos(x);
    case 5 % SiLU
        net.f = @(x) x./(1+exp(-x));
        net.df = @(x) 1./(exp(-x) + 1) + (x.*exp(-x))./(exp(-x) + 1).^2;
    case 6 % Gaussian
        net.f = @(x) exp(-x.^2);
        net.df = @(x) -2*x.*exp(-x.^2);
end

%% Train the network
switch 0
    case 0 % stochastic gradient descent
        for epoch = 1:1e4
            if ~mod(epoch,5e2)
                fprintf("Epoch %d\n",epoch);
            end
            for k = 1:length(xt)
                net.update_sgd(xt(k)*x_scale,yt(k)*y_scale);
            end
        end
    case 1 % extended Kalman filter
        P = eye(net.np);
        Q = 1e-4*eye(net.np);
        R = 1e-2*eye(net.sz(end));
        for epoch = 1:10
            for k = 1:length(xt)
                P = net.update_ekf(xt(k)*x_scale,yt(k)*y_scale,P,Q,R);
            end
        end
    case 2 % Levenberg-Marquardt algorithm
        [iter,resnorm] = net.train_lm(xt(:)*x_scale,yt(:)*y_scale);
end

%% Evaluate the network
xg = linspace(min(xt),max(xt),1001);
yg = zeros(size(xg));
grad_net = zeros(size(xg));
for k = 1:numel(xg)
    grad_net(k) = net.jacobian(xg(k)*x_scale)*(x_scale/y_scale);
    yg(k) = net.Y{end}/y_scale;
end
grad_num = gradient(yg,xg(2)-xg(1));

%% Plot
figure
subplot(2,1,1)
plot(xt,yt,'*')
grid on
hold on
plot(xg,yg,'--')
xlabel('x')
ylabel('y')
ax(1) = gca;
legend('Data','Fitting')
subplot(2,1,2)
plot(xg,grad_num,'-.')
grid on
hold on
plot(xg,grad_net,'--')
xlabel('x')
ylabel('dy/dx')
ax(2) = gca;
legend('Numerical','Network')
linkaxes(ax,'x')
