#ifndef MLPNET_H
#define MLPNET_H

#include <stddef.h>

// Multilayer perceptron (MLP) neural network
typedef struct {
  size_t* sz; // layer sizes, including input and output layers
  size_t nh; // number of hidden layers
  size_t np; // total number of parameters (biases and weights)
  float (*f)(float); // activation function
  float (*df)(float); // derivative of the activation function
  float** Y; // output vectors for each layer
  float** B; // vectors of biases
  float** W; // matrices of weights arranged in row-major order
  float* work; // workspace memory
  float eta; // SGD's learning rate
  int itermax;// LM's maximum number of iterations.
  float tol; // LM's relative termination tolerance
  float rho; // LM's initial damping factor
  float mu; // LM's damping adjustment factor (must be >= 1)
} Mlpnet;

// Initialize an MLP network with nh hidden layers and 
// sz = { n_in, n_1, n_2, ..., n_nh, n_out }, where n_in
// is the number of inputs, n_out is the number of 
// outputs and n_i is the number of neurons in the i-th 
// hidden layer, where 1 <= i <= nh.
// Return 0 on success, -1 on allocation failure.
int mlpnet_init(Mlpnet* net, size_t* sz, size_t nh);

// Free the allocated memory.
void mlpnet_free(Mlpnet* net);

// Evaluate the network at x and update Y. Return a 
// pointer to the vector of network outputs.
float* mlpnet_eval(Mlpnet* net, const float* x);

// Compute the gradient of the loss function w.r.t. the 
// network parameters by backpropagation at (x, y), then 
// update W and B by stochastic gradient descent (SGD). 
// Return the loss value computed before the update. The
// function also updates Y by evaluating the network at x.
float mlpnet_update_sgd(Mlpnet* net, const float* x, const float* y);

// Update W and B by extended Kalman filter (EKF) based on 
// the new observation (x, y). P is the covariance matrix 
// of the parameter estimates and must be supplied as a full
// matrix. Q_diag and R_diag contain the diagonal elements of 
// the process noise and the measurement noise covariance 
// matrices, respectively. The array work is provides workspace
// memory and must have a minimum length of m * (2 * np + m), 
// where m is the number of outputs and np is the total number of 
// parameters. Return the loss value computed before the update.
// The function also updates Y by evaluating the network at x.
float mlpnet_update_ekf(Mlpnet* net, const float* x, const float* y,
  float* P, const float* Q_diag, const float* R_diag, float* work);

// Compute the Jacobian matrix J at x and store its 
// elements in row-major order. The function also
// updates Y by evaluating the network at x.
void mlpnet_jacobian(Mlpnet* net, const float* x, float* J);

// Train the MLP neural network by Levenberg-Marquardt (LM)
// algorithm. X and Y are the arrays of training inputs and
// outputs, respectively; their elements must be stored in 
// row-major order. Each row of X and Y must correspond to 
// one observation. The total number of observations is n.
// The array work is the workspace memory. If this is a null
// pointer, the workspace memory is automatically allocated
// by the function. Otherwise, the workspace memory must be
// provided by the caller, and work must have a minimum 
// length of (m * n + np) * (np + 2), where m is the number
// of outputs and np is the total number of parameters.
// If allocation fails, the function returns -1. Otherwise,
// it returns the number of iterations taken.
int mlpnet_train_lm(Mlpnet* net, const float* X, const float* Y,
  size_t n, float* work);

#endif
