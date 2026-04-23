# Results

## Table

| Lambda | Accuracy | Sparsity |
|--------|---------|----------|
| 0.001  | 43.08%  | 59.79%   |
| 0.01   | 30.32%  | 60.03%   |
| 0.1    | 10.00%  | 59.95%   |

## Explanation

L1 regularization encourages sparsity by pushing gate values toward zero, removing unnecessary weights.

## Observation

As λ increases, accuracy decreases while sparsity remains high.