use crate::{
    data::{BevBatch, BevBatcher, create_dataset}, // data.rs からインポート
    model::{BevCnn, BevCnnConfig}, // model.rs からインポート
};
use burn::{
    config::Config,
    data::dataloader::DataLoaderBuilder,
    nn::loss::CrossEntropyLossConfig,
    optim::AdamWConfig, // AdamW を使用
    prelude::*, // burn::prelude::* をインポート
    record::CompactRecorder,
    tensor::backend::{AutodiffBackend, Backend},
    train::{
        metric::{AccuracyMetric, LossMetric},
        ClassificationOutput, LearnerBuilder, LearningStrategy, TrainOutput, TrainStep, ValidStep,
    },
};

// --- 1. モデルに学習用のヘルパーメソッドを追加 ---
impl<B: Backend> BevCnn<B> {
    /// フォワードパスと損失計算をカプセル化
    pub fn forward_classification(
        &self,
        features: Tensor<B, 4>,
        labels: Tensor<B, 1, Int>,
    ) -> ClassificationOutput<B> {
        let output = self.forward(features);
        let loss = CrossEntropyLossConfig::new()
            .init(&output.device())
            .forward(output.clone(), labels.clone());

        ClassificationOutput::new(loss, output, labels)
    }
}

// --- 2. TrainStep (訓練ステップ) の実装 ---
impl<B: AutodiffBackend> TrainStep<BevBatch<B>, ClassificationOutput<B>> for BevCnn<B> {
    fn step(&self, batch: BevBatch<B>) -> TrainOutput<ClassificationOutput<B>> {
        // forward_classification で損失を計算
        let item = self.forward_classification(batch.features, batch.labels);
        
        // 損失から勾配を計算 (backward)
        TrainOutput::new(self, item.loss.backward(), item)
    }
}

// --- 3. ValidStep (検証ステップ) の実装 ---
impl<B: Backend> ValidStep<BevBatch<B>, ClassificationOutput<B>> for BevCnn<B> {
    fn step(&self, batch: BevBatch<B>) -> ClassificationOutput<B> {
        // 勾配を計算しない (backward なし)
        self.forward_classification(batch.features, batch.labels)
    }
}

// --- 4. 学習全体の Config ---
#[derive(Config, Debug)]
pub struct TrainingConfig {
    pub model: BevCnnConfig,
    pub optimizer: AdamWConfig,
    #[config(default = 10)]
    pub num_epochs: usize,
    #[config(default = 32)]
    pub batch_size: usize,
    #[config(default = 1.0e-4)]
    pub learning_rate: f64,
    #[config(default = 42)]
    pub seed: u64,
}

// --- 5. アーティファクトディレクトリ作成 ---
fn create_artifact_dir(artifact_dir: &str) {
    std::fs::remove_dir_all(artifact_dir).ok();
    std::fs::create_dir_all(artifact_dir).ok();
}

// --- 6. train 関数 (main から呼ばれる) ---
pub fn train<B: AutodiffBackend>(artifact_dir: &str, config: TrainingConfig, device: B::Device) {
    create_artifact_dir(artifact_dir);
    config
        .save(format!("{artifact_dir}/features_C5.json"))
        .expect("Config should be saved successfully");

    B::seed(&device, config.seed); // 再現性のためのシード

    // --- データローダー ---
    let batcher_train = BevBatcher::<B>::new();
    let batcher_val = BevBatcher::<B::InnerBackend>::new(); // 検証は Autodiff 不要

    let dataset_train = create_dataset::<B>("data/input/dataset/features_C5/train", &device);
    let dataset_val = create_dataset::<B::InnerBackend>("data/input/dataset/features_C5/val", &device);
    
    // println!(
    //     "Dataset loaded: Train items: {}, Val items: {}",
    //     dataset_train.len(),
    //     dataset_val.len()
    // );

    let dataloader_train = DataLoaderBuilder::new(batcher_train)
        .batch_size(config.batch_size)
        .shuffle(config.seed) // シードは B::seed で設定済み
        .build(dataset_train);

    let dataloader_val = DataLoaderBuilder::new(batcher_val)
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .build(dataset_val);

    // --- Learner ---
    let learner = LearnerBuilder::new(artifact_dir)
        .metric_train_numeric(AccuracyMetric::new())
        .metric_valid_numeric(AccuracyMetric::new())
        .metric_train_numeric(LossMetric::new())
        .metric_valid_numeric(LossMetric::new())
        .with_file_checkpointer(CompactRecorder::new())
        .learning_strategy(LearningStrategy::SingleDevice(device.clone()))
        .num_epochs(config.num_epochs)
        .summary()
        .build(
            config.model.init::<B>(&device),
            config.optimizer.init(),
            config.learning_rate,
        );

    // --- 学習実行 ---
    println!("Starting training...");
    let result = learner.fit(dataloader_train, dataloader_val);
    println!("Training complete.");

    // --- モデル保存 ---
    result
        .model
        .save_file(format!("{artifact_dir}/model"), &CompactRecorder::new())
        .expect("Trained model should be saved successfully");
}