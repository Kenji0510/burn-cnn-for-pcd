use burn::config::Config;
use burn::module::Module;
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::pool::{MaxPool2d, MaxPool2dConfig};
use burn::nn::{
    BatchNorm, BatchNormConfig, Dropout, DropoutConfig, Linear, LinearConfig, PaddingConfig2d, Relu};
use burn::tensor::backend::Backend;
use burn::tensor::Tensor;

// --- 1. 設定(Config)を定義 ---
#[derive(Config, Debug)]
pub struct BevCnnConfig {
    #[config(default = 3)] // num_classes は TrainingConfig から移動
    pub num_classes: usize,
    #[config(default = 256)]
    pub hidden_size: usize,
    #[config(default = 0.5)]
    pub dropout: f64,
}

// --- 2. モデルの部品を定義 ---
#[derive(Module, Debug)]
pub struct BevCnn<B: Backend> {
    conv1: Conv2d<B>,
    bn1: BatchNorm<B>,
    conv2: Conv2d<B>,
    bn2: BatchNorm<B>,
    conv3: Conv2d<B>,
    bn3: BatchNorm<B>,
    pool: MaxPool2d,
    dropout: Dropout,
    fc1: Linear<B>,
    bn_fc1: BatchNorm<B>,
    fc2: Linear<B>,
    relu: Relu,
    flattened: usize,
}

// --- 3. Config からモデルを初期化 ---
impl BevCnnConfig {
    pub fn init<B: Backend>(&self, device: &B::Device) -> BevCnn<B> {
        let c1_channels = 32;
        let c2_channels = 64;
        let c3_channels = 128;
        let input_size_fc1 = c3_channels * 6 * 6;

        BevCnn {
            conv1: Conv2dConfig::new([7, c1_channels], [3, 3])
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            bn1: BatchNormConfig::new(c1_channels).init(device),
            pool: MaxPool2dConfig::new([2, 2])
                .with_strides([2, 2])
                .init(),
            conv2: Conv2dConfig::new([c1_channels, c2_channels], [3, 3])
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            bn2: BatchNormConfig::new(c2_channels).init(device),
            conv3: Conv2dConfig::new([c2_channels, c3_channels], [3, 3])
                .with_padding(PaddingConfig2d::Same)
                .init(device),
            bn3: BatchNormConfig::new(c3_channels).init(device),
            fc1: LinearConfig::new(input_size_fc1, self.hidden_size).init(device),
            bn_fc1: BatchNormConfig::new(self.hidden_size).init(device),
            fc2: LinearConfig::new(self.hidden_size, self.num_classes).init(device),
            relu: Relu::new(),
            dropout: DropoutConfig::new(self.dropout).init(),
            flattened: input_size_fc1,
        }
    }
}

// --- 4. 順伝播の定義 ---
impl<B: Backend> BevCnn<B> {
    pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 2> {
        let b_size = x.dims()[0];
        // Conv -> BatchNorm -> ReLU -> Pool
        let x = self.conv1.forward(x);
        let x = self.bn1.forward(x); // 1. 適用
        let x = self.relu.forward(x);
        let x = self.pool.forward(x);

        let x = self.conv2.forward(x);
        let x = self.bn2.forward(x); // 1. 適用
        let x = self.relu.forward(x);
        let x = self.pool.forward(x);
        
        let x = self.conv3.forward(x);
        let x = self.bn3.forward(x); // 1. 適用
        let x = self.relu.forward(x);
        let x = self.pool.forward(x);

        // Reshape (チャンネル数を変更したのでハードコードせず -1 で自動計算)
        let x = x.reshape([b_size, self.flattened]);
        
        // Linear -> BatchNorm -> ReLU -> Dropout
        let x = self.fc1.forward(x);
        let x = self.bn_fc1.forward(x); // 1. 適用
        let x = self.relu.forward(x);
        let x = self.dropout.forward(x);
        
        self.fc2.forward(x)
    }
}