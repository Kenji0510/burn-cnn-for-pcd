```bash
kenji@infolab-RTX3070ti:~/workspace/rust/burn_for_pcd$ cargo run --release
   Compiling burn_for_pcd v0.1.0 (/home/kenji/workspace/rust/burn_for_pcd)
    Finished `release` profile [optimized] target(s) in 1m 59s
     Running `target/release/burn_for_pcd`
======================== Learner Summary ========================
Model:
BevCnn {
  conv1: Conv2d {ch_in: 4, ch_out: 16, stride: [1, 1], kernel_size: [3, 3], dilation: [1, 1], groups: 1, padding: Same, params: 592}
  conv2: Conv2d {ch_in: 16, ch_out: 32, stride: [1, 1], kernel_size: [3, 3], dilation: [1, 1], groups: 1, padding: Same, params: 4640}
  conv3: Conv2d {ch_in: 32, ch_out: 64, stride: [1, 1], kernel_size: [3, 3], dilation: [1, 1], groups: 1, padding: Same, params: 18496}
  pool: MaxPool2d {kernel_size: [2, 2], stride: [2, 2], padding: Valid, dilation: [1, 1]}
  dropout: Dropout {prob: 0.5}
  fc1: Linear {d_input: 2304, d_output: 128, bias: true, params: 295040}
  fc2: Linear {d_input: 128, d_output: 3, bias: true, params: 387}
  relu: Relu
  params: 319155
}
Total Epochs: 10


| Split | Metric   | Min.     | Epoch    | Max.     | Epoch    |
|-------|----------|----------|----------|----------|----------|
| Train | Accuracy | 63.348   | 1        | 96.109   | 10       |
| Train | Loss     | 0.155    | 10       | 0.911    | 1        |
| Valid | Accuracy | 48.571   | 1        | 74.286   | 10       |
| Valid | Loss     | 0.671    | 10       | 0.888    | 1        |

```
```bash
======================== Learner Summary ========================
Model:
BevCnn {
  conv1: Conv2d {ch_in: 4, ch_out: 16, stride: [1, 1], kernel_size: [3, 3], dilation: [1, 1], groups: 1, padding: Same, params: 592}
  conv2: Conv2d {ch_in: 16, ch_out: 32, stride: [1, 1], kernel_size: [3, 3], dilation: [1, 1], groups: 1, padding: Same, params: 4640}
  conv3: Conv2d {ch_in: 32, ch_out: 64, stride: [1, 1], kernel_size: [3, 3], dilation: [1, 1], groups: 1, padding: Same, params: 18496}
  pool: MaxPool2d {kernel_size: [2, 2], stride: [2, 2], padding: Valid, dilation: [1, 1]}
  dropout: Dropout {prob: 0.5}
  fc1: Linear {d_input: 2304, d_output: 128, bias: true, params: 295040}
  fc2: Linear {d_input: 128, d_output: 3, bias: true, params: 387}
  relu: Relu
  params: 319155
}
Total Epochs: 40


| Split | Metric   | Min.     | Epoch    | Max.     | Epoch    |
|-------|----------|----------|----------|----------|----------|
| Train | Accuracy | 64.072   | 1        | 99.819   | 39       |
| Train | Loss     | 0.012    | 39       | 0.900    | 1        |
| Valid | Accuracy | 48.571   | 1        | 83.810   | 40       |
| Valid | Loss     | 0.458    | 40       | 0.888    | 31       |
```
```bash
======================== Learner Summary ========================
Model:
BevCnn {
  conv1: Conv2d {ch_in: 4, ch_out: 16, stride: [1, 1], kernel_size: [3, 3], dilation: [1, 1], groups: 1, padding: Same, params: 592}
  conv2: Conv2d {ch_in: 16, ch_out: 32, stride: [1, 1], kernel_size: [3, 3], dilation: [1, 1], groups: 1, padding: Same, params: 4640}
  conv3: Conv2d {ch_in: 32, ch_out: 64, stride: [1, 1], kernel_size: [3, 3], dilation: [1, 1], groups: 1, padding: Same, params: 18496}
  pool: MaxPool2d {kernel_size: [2, 2], stride: [2, 2], padding: Valid, dilation: [1, 1]}
  dropout: Dropout {prob: 0.5}
  fc1: Linear {d_input: 2304, d_output: 128, bias: true, params: 295040}
  fc2: Linear {d_input: 128, d_output: 3, bias: true, params: 387}
  relu: Relu
  params: 319155
}
Total Epochs: 40


| Split | Metric   | Min.     | Epoch    | Max.     | Epoch    |
|-------|----------|----------|----------|----------|----------|
| Train | Accuracy | 64.072   | 1        | 99.819   | 39       |
| Train | Loss     | 0.012    | 39       | 0.900    | 1        |
| Valid | Accuracy | 48.571   | 1        | 84.048   | 40       |
| Valid | Loss     | 0.439    | 22       | 0.927    | 31       |

```

```bash
Thu Nov 13 17:16:42 2025       
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 580.95.05              Driver Version: 580.95.05      CUDA Version: 13.0     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                 Persistence-M | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 3070 Ti     Off |   00000000:01:00.0 Off |                  N/A |
|  0%   38C    P2             18W /  290W |     277MiB /   8192MiB |      1%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A            1344      G   /usr/lib/xorg/Xorg                        4MiB |
|    0   N/A  N/A            1608    C+G   ...c/gnome-remote-desktop-daemon        163MiB |
|    0   N/A  N/A          207699    C+G   target/release/burn_for_pcd              60MiB |
+-----------------------------------------------------------------------------------------+

--- [Running Evaluation] ---
--- Evaluation Start ---
Loading model from: data/output/model
Loading test dataset from: data/input/test
Found 420 test items.
Running inference on test items...

--- Evaluation Results ---
Total Items:         420
Correct Predictions: 353
Overall Accuracy:    84.05%

--- Performance Metrics ---
Total Processing Time:     0.967s
Total Inference Time:      0.476s
Pure Inference Time (sum): 0.149s

Average per Item:          0.0004s (0.35 ms)
Min per Item:              0.0002s (0.18 ms)
Max per Item:              0.0653s (65.29 ms)

Throughput:                2822.48 items/sec

--- Accuracy per Class ---
  person      : 89.22% (182/204)
  box_person  : 79.17% (171/216)
  other       : 0.00% (0/0)
--------------------------

Model: 16 -> 32 -> 64
```

```bash
======================== Learner Summary ========================
Model:
BevCnn {
  conv1: Conv2d {ch_in: 4, ch_out: 32, stride: [1, 1], kernel_size: [3, 3], dilation: [1, 1], groups: 1, padding: Same, params: 1184}
  bn1: BatchNorm {num_features: 32, momentum: 0.1, epsilon: 0.00001, params: 128}
  conv2: Conv2d {ch_in: 32, ch_out: 64, stride: [1, 1], kernel_size: [3, 3], dilation: [1, 1], groups: 1, padding: Same, params: 18496}
  bn2: BatchNorm {num_features: 64, momentum: 0.1, epsilon: 0.00001, params: 256}
  conv3: Conv2d {ch_in: 64, ch_out: 128, stride: [1, 1], kernel_size: [3, 3], dilation: [1, 1], groups: 1, padding: Same, params: 73856}
  bn3: BatchNorm {num_features: 128, momentum: 0.1, epsilon: 0.00001, params: 512}
  pool: MaxPool2d {kernel_size: [2, 2], stride: [2, 2], padding: Valid, dilation: [1, 1]}
  dropout: Dropout {prob: 0.5}
  fc1: Linear {d_input: 4608, d_output: 128, bias: true, params: 589952}
  bn_fc1: BatchNorm {num_features: 128, momentum: 0.1, epsilon: 0.00001, params: 512}
  fc2: Linear {d_input: 128, d_output: 3, bias: true, params: 387}
  relu: Relu
  flattened: 4608
  params: 685283
}
Total Epochs: 40


| Split | Metric   | Min.     | Epoch    | Max.     | Epoch    |
|-------|----------|----------|----------|----------|----------|
| Train | Accuracy | 87.692   | 1        | 100.000  | 40       |
| Train | Loss     | 6.362e-3 | 40       | 0.471    | 1        |
| Valid | Accuracy | 51.429   | 1        | 89.762   | 38       |
| Valid | Loss     | 0.245    | 38       | 2.440    | 1        |

```

```bash
--- Evaluation Start ---
Loading model from: data/output/model
Loading test dataset from: data/input/test
Found 420 test items.
Running inference on test items...

--- Evaluation Results ---
Total Items:         420
Correct Predictions: 371
Overall Accuracy:    88.33%

--- Performance Metrics ---
Total Processing Time:     1.802s
Total Inference Time:      1.318s
Pure Inference Time (sum): 0.747s

Average per Item:          0.0018s (1.78 ms)
Min per Item:              0.0003s (0.27 ms)
Max per Item:              0.6232s (623.15 ms)

Throughput:                562.22 items/sec

--- Accuracy per Class ---
  person      : 90.69% (185/204)
  box_person  : 86.11% (186/216)
  other       : 0.00% (0/0)
--------------------------

```

```bash
kenji@infolab-RTX3070ti:~/workspace/rust/burn_for_pcd$ ./target/release/burn_for_pcd 
======================== Learner Summary ========================
Model:
BevCnn {
  conv1: Conv2d {ch_in: 7, ch_out: 32, stride: [1, 1], kernel_size: [3, 3], dilation: [1, 1], groups: 1, padding: Same, params: 2048}
  bn1: BatchNorm {num_features: 32, momentum: 0.1, epsilon: 0.00001, params: 128}
  conv2: Conv2d {ch_in: 32, ch_out: 64, stride: [1, 1], kernel_size: [3, 3], dilation: [1, 1], groups: 1, padding: Same, params: 18496}
  bn2: BatchNorm {num_features: 64, momentum: 0.1, epsilon: 0.00001, params: 256}
  conv3: Conv2d {ch_in: 64, ch_out: 128, stride: [1, 1], kernel_size: [3, 3], dilation: [1, 1], groups: 1, padding: Same, params: 73856}
  bn3: BatchNorm {num_features: 128, momentum: 0.1, epsilon: 0.00001, params: 512}
  pool: MaxPool2d {kernel_size: [2, 2], stride: [2, 2], padding: Valid, dilation: [1, 1]}
  dropout: Dropout {prob: 0.5}
  fc1: Linear {d_input: 4608, d_output: 256, bias: true, params: 1179904}
  bn_fc1: BatchNorm {num_features: 256, momentum: 0.1, epsilon: 0.00001, params: 1024}
  fc2: Linear {d_input: 256, d_output: 3, bias: true, params: 771}
  relu: Relu
  flattened: 4608
  params: 1276995
}
Total Epochs: 40


| Split | Metric   | Min.     | Epoch    | Max.     | Epoch    |
|-------|----------|----------|----------|----------|----------|
| Train | Accuracy | 89.955   | 1        | 100.000  | 40       |
| Train | Loss     | 2.061e-3 | 38       | 0.382    | 1        |
| Valid | Accuracy | 51.429   | 1        | 88.333   | 39       |
| Valid | Loss     | 0.283    | 39       | 4.265    | 1        |
```

```bash
kenji@infolab-RTX3070ti:~/workspace/rust/burn_for_pcd$ ./target/release/burn_for_pcd 

--- [Running Evaluation] ---
--- Evaluation Start ---
Loading model from: data/output/model/features_C7
Loading test dataset from: data/input/test/features_C7
Found 420 test items.
Running inference on test items...

--- Evaluation Results ---
Total Items:         420
Correct Predictions: 362
Overall Accuracy:    86.19%

--- Performance Metrics ---
Total Processing Time:     2.277s
Total Inference Time:      1.635s
Pure Inference Time (sum): 0.993s

Average per Item:          0.0024s (2.36 ms)
Min per Item:              0.0003s (0.29 ms)
Max per Item:              0.8546s (854.59 ms)

Throughput:                423.13 items/sec

--- Accuracy per Class ---
  person      : 94.12% (192/204)
  box_person  : 78.70% (170/216)
  other       : 0.00% (0/0)
--------------------------

```

# 7channels, Using data: 20251110, 20251111, 20251114
```bash
Model:
BevCnn {
  conv1: Conv2d {ch_in: 7, ch_out: 32, stride: [1, 1], kernel_size: [3, 3], dilation: [1, 1], groups: 1, padding: Same, params: 2048}
  bn1: BatchNorm {num_features: 32, momentum: 0.1, epsilon: 0.00001, params: 128}
  conv2: Conv2d {ch_in: 32, ch_out: 64, stride: [1, 1], kernel_size: [3, 3], dilation: [1, 1], groups: 1, padding: Same, params: 18496}
  bn2: BatchNorm {num_features: 64, momentum: 0.1, epsilon: 0.00001, params: 256}
  conv3: Conv2d {ch_in: 64, ch_out: 128, stride: [1, 1], kernel_size: [3, 3], dilation: [1, 1], groups: 1, padding: Same, params: 73856}
  bn3: BatchNorm {num_features: 128, momentum: 0.1, epsilon: 0.00001, params: 512}
  pool: MaxPool2d {kernel_size: [2, 2], stride: [2, 2], padding: Valid, dilation: [1, 1]}
  dropout: Dropout {prob: 0.5}
  fc1: Linear {d_input: 4608, d_output: 256, bias: true, params: 1179904}
  bn_fc1: BatchNorm {num_features: 256, momentum: 0.1, epsilon: 0.00001, params: 1024}
  fc2: Linear {d_input: 256, d_output: 3, bias: true, params: 771}
  relu: Relu
  flattened: 4608
  params: 1276995
}
Total Epochs: 40


| Split | Metric   | Min.     | Epoch    | Max.     | Epoch    |
|-------|----------|----------|----------|----------|----------|
| Train | Accuracy | 83.934   | 1        | 100.000  | 40       |
| Train | Loss     | 2.441e-3 | 29       | 0.511    | 1        |
| Valid | Accuracy | 53.377   | 1        | 96.291   | 26       |
| Valid | Loss     | 0.106    | 27       | 1.151    | 1        |
```

```bash
--- Evaluation Results ---
Total Items:         420
Correct Predictions: 407
Overall Accuracy:    96.90%

--- Performance Metrics ---
Total Processing Time:     1.614s
Total Inference Time:      0.832s
Pure Inference Time (sum): 0.222s

Average per Item:          0.0005s (0.53 ms)
Min per Item:              0.0003s (0.28 ms)
Max per Item:              0.0879s (87.90 ms)

Throughput:                1893.05 items/sec

--- Accuracy per Class ---
  person      : 97.06% (198/204)
  box_person  : 96.76% (209/216)
  other       : 0.00% (0/0)
--------------------------
```

# Second: 7channels, Using data: 20251110, 20251111, 20251114
```bash
  conv1: Conv2d {ch_in: 7, ch_out: 32, stride: [1, 1], kernel_size: [3, 3], dilation: [1, 1], groups: 1, padding: Same, params: 2048}
  bn1: BatchNorm {num_features: 32, momentum: 0.1, epsilon: 0.00001, params: 128}
  conv2: Conv2d {ch_in: 32, ch_out: 64, stride: [1, 1], kernel_size: [3, 3], dilation: [1, 1], groups: 1, padding: Same, params: 18496}
  bn2: BatchNorm {num_features: 64, momentum: 0.1, epsilon: 0.00001, params: 256}
  conv3: Conv2d {ch_in: 64, ch_out: 128, stride: [1, 1], kernel_size: [3, 3], dilation: [1, 1], groups: 1, padding: Same, params: 73856}
  bn3: BatchNorm {num_features: 128, momentum: 0.1, epsilon: 0.00001, params: 512}
  pool: MaxPool2d {kernel_size: [2, 2], stride: [2, 2], padding: Valid, dilation: [1, 1]}
  dropout: Dropout {prob: 0.5}
  fc1: Linear {d_input: 4608, d_output: 256, bias: true, params: 1179904}
  bn_fc1: BatchNorm {num_features: 256, momentum: 0.1, epsilon: 0.00001, params: 1024}
  fc2: Linear {d_input: 256, d_output: 3, bias: true, params: 771}
  relu: Relu
  flattened: 4608
  params: 1276995
}
Total Epochs: 20


| Split | Metric   | Min.     | Epoch    | Max.     | Epoch    |
|-------|----------|----------|----------|----------|----------|
| Train | Accuracy | 79.630   | 1        | 100.000  | 13       |
| Train | Loss     | 0.019    | 20       | 0.603    | 1        |
| Valid | Accuracy | 82.683   | 1        | 94.595   | 13       |
| Valid | Loss     | 0.146    | 13       | 0.442    | 1        |

```

```bash

```