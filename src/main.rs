use burn::{
    // backend::{Autodiff, WebGpu},
    backend::{Autodiff, WebGpu},
    optim::AdamWConfig,
};

// 1. 他のモジュールを読み込む
mod data;
mod model;
mod training;

use burn_for_pcd::inference::evaluate;
// use burn_tch::{LibTorch, LibTorchDevice};
// 2. モジュールから型をインポート
use model::BevCnnConfig;
use training::TrainingConfig; // training.rs から TrainingConfig をインポート

// 3. バックエンドを定義
// type MyBackend = Wgpu<AutoGraphicsApi, f32, i32>;
type MyBackend = WebGpu<f32, i32>;
// type MyBackend = LibTorch<f32>;
type MyAutodiffBackend = Autodiff<MyBackend>;

type MyInferenceBackend = MyBackend;

fn main() {
    // 1. デバイスをセットアップ
    let device = burn::backend::wgpu::WgpuDevice::default();
    // let device = LibTorchDevice::default();
    println!("Using device: {:?}", device);

    // 2. 学習アーティファクトの保存先
    let artifact_dir = "data/output/model/features_C5";

    // 3. 学習Configを初期化
    let config = TrainingConfig {
        model: BevCnnConfig {
            num_classes: 3,
            hidden_size: 256,
            dropout: 0.5,
        },
        optimizer: AdamWConfig::new().with_weight_decay(0.01),
        num_epochs: 20,
        batch_size: 32,
        learning_rate: 1.0e-4,
        seed: 42,
    };

    // 4. training::train 関数を呼び出し
    // training::train::<MyAutodiffBackend>(artifact_dir, config, device.clone());

    // --- (オプション) 単一ファイルの推論 ---
    // println!("\n--- [Running Single Inference] ---");
    // let test_item_path = Path::new("data/input/person/run_1/frame_001.json"); // 例
    // infer::<MyInferenceBackend>(artifact_dir, device.clone(), test_item_path);


    // --- 評価（精度集計）の実行 ---
    println!("\n--- [Running Evaluation] ---");
    // 評価用（テスト用）のデータディレクトリを指定
    // ※学習用データとは別のディレクトリ（例: "data/input_test"）を指定するのが理想です
    let test_dir = "data/input/test/features_C5"; // このパスはご自身の環境に合わせてください

    evaluate::<MyInferenceBackend>(artifact_dir, device.clone(), test_dir);
}