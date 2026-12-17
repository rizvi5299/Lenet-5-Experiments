# Revisiting LeNet-5

I tested whether modern activation functions and pooling methods could improve LeNet-5’s ability to recognize handwritten digits. I compared 12 combinations on MNIST, then trained the best design from scratch on Oracle-MNIST to see how well it could recognize ancient Chinese characters.

The best combination paired GELU with LeNet-5’s original learnable subsampling. It achieved **98.77% test accuracy on MNIST** and **83.23% on Oracle-MNIST**.
