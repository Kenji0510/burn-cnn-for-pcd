use crate::data::{self, BevBatcher};
use crate::training::TrainingConfig;
use burn::data::dataloader::batcher::Batcher;
use burn::data::dataset::Dataset;
use burn::{
    prelude::*,
    record::{CompactRecorder, Recorder},
};
use std::time::Instant; // 追加

/// データセット全体でモデルの評価（推論と精度集計）を実行します。
pub fn evaluate<B: Backend>(
    artifact_dir: &str,
    device: B::Device,
    test_data_dir: &str,
) {
    // 全体の処理時間測定開始
    let total_start = Instant::now();

    let labels = ["person", "box_person", "other"];

    println!("--- Evaluation Start ---");
    println!("Loading model from: {}", artifact_dir);

    let config = TrainingConfig::load(format!("{artifact_dir}/features_C5.json"))
        .expect("Config should exist for the model; run train first");

    let record = CompactRecorder::new()
        .load(format!("{artifact_dir}/model").into(), &device)
        .expect("Trained model should exist; run train first");

    let model = config.model.init::<B>(&device).load_record(record);

    println!("Loading test dataset from: {}", test_data_dir);
    let dataset = data::create_dataset::<B>(test_data_dir, &device);
    let total_items = dataset.len();

    if total_items == 0 {
        println!("No items found in [{}]. Exiting evaluation.", test_data_dir);
        return;
    }
    println!("Found {} test items.", total_items);

    let batcher = BevBatcher::<B>::new();

    let mut correct_count = 0;
    let mut class_correct = vec![0; labels.len()];
    let mut class_total = vec![0; labels.len()];

    // 混同行列の初期化 (actual x predicted)
    let mut confusion_matrix = vec![vec![0; labels.len()]; labels.len()];

    // 推論時間の統計用
    let mut inference_times = Vec::with_capacity(total_items);

    println!("Running inference on test items...");
    let inference_total_start = Instant::now();

    for i in 0..total_items {
        let item = dataset.get(i).expect("Dataset item should exist");

        let actual_label_tensor = item.label.clone();
        let actual_index = actual_label_tensor
            .into_scalar()
            .elem::<i32>() as usize;

        let batch = batcher.batch(vec![item], &device);

        // 個別の推論時間を測定
        let item_start = Instant::now();
        let output = model.forward(batch.features);
        let item_duration = item_start.elapsed();
        inference_times.push(item_duration.as_secs_f64());

        let predicted_index = output
            .argmax(1)
            .flatten::<1>(0, 1)
            .into_scalar()
            .elem::<i32>() as usize;

        // 混同行列を更新
        confusion_matrix[actual_index][predicted_index] += 1;

        if predicted_index == actual_index {
            correct_count += 1;
            class_correct[actual_index] += 1;
        }
        class_total[actual_index] += 1;
    }

    let inference_total_duration = inference_total_start.elapsed();
    let total_duration = total_start.elapsed();

    // 推論時間の統計計算
    let total_inference_time: f64 = inference_times.iter().sum();
    let avg_inference_time = total_inference_time / total_items as f64;
    let min_inference_time = inference_times.iter().cloned().fold(f64::INFINITY, f64::min);
    let max_inference_time = inference_times.iter().cloned().fold(f64::NEG_INFINITY, f64::max);

    // 精度計算
    let overall_accuracy = if total_items > 0 {
        (correct_count as f64) / (total_items as f64) * 100.0
    } else {
        0.0
    };

    // 結果表示
    println!("\n--- Evaluation Results ---");
    println!("Total Items:         {}", total_items);
    println!("Correct Predictions: {}", correct_count);
    println!("Overall Accuracy:    {:.2}%", overall_accuracy);

    println!("\n--- Performance Metrics ---");
    println!("Total Processing Time:     {:.3}s", total_duration.as_secs_f64());
    println!("Total Inference Time:      {:.3}s", inference_total_duration.as_secs_f64());
    println!("Pure Inference Time (sum): {:.3}s", total_inference_time);
    println!();
    println!("Average per Item:          {:.4}s ({:.2} ms)", avg_inference_time, avg_inference_time * 1000.0);
    println!("Min per Item:              {:.4}s ({:.2} ms)", min_inference_time, min_inference_time * 1000.0);
    println!("Max per Item:              {:.4}s ({:.2} ms)", max_inference_time, max_inference_time * 1000.0);
    println!();
    println!("Throughput:                {:.2} items/sec", total_items as f64 / total_inference_time);

    println!("\n--- Accuracy per Class ---");
    for i in 0..labels.len() {
        let class_acc = if class_total[i] > 0 {
            (class_correct[i] as f64) / (class_total[i] as f64) * 100.0
        } else {
            0.0
        };
        println!(
            "  {:<12}: {:.2}% ({}/{})",
            labels[i], class_acc, class_correct[i], class_total[i]
        );
    }

    // ========== 混同行列の表示 ==========
    println!("\n--- Confusion Matrix ---");
    println!("Rows: Actual | Columns: Predicted\n");
    
    // ヘッダー行
    print!("               ");
    for label in &labels {
        print!("| {:^12} ", label);
    }
    println!("|");
    
    // 区切り線
    print!("---------------|");
    for _ in &labels {
        print!("--------------|");
    }
    println!();
    
    // データ行
    for (i, actual_label) in labels.iter().enumerate() {
        print!("{:^15}|", actual_label);
        for j in 0..labels.len() {
            let count = confusion_matrix[i][j];
            let total = class_total[i];
            let percentage = if total > 0 {
                (count as f64 / total as f64) * 100.0
            } else {
                0.0
            };
            
            // 対角線（正解）は強調表示
            if i == j {
                print!(" {:>4} ({:>5.1}%)|", count, percentage);
            } else {
                print!(" {:>4} ({:>5.1}%)|", count, percentage);
            }
        }
        println!();
    }

    // ========== クラスごとの詳細メトリクス ==========
    println!("\n--- Detailed Class Metrics ---");
    println!("{:<12} | {:>10} | {:>10} | {:>10} | {:>10}", 
             "Class", "Precision", "Recall", "F1-Score", "Support");
    println!("-------------|------------|------------|------------|------------|");
    
    for i in 0..labels.len() {
        // Precision: TP / (TP + FP)
        let tp = confusion_matrix[i][i];
        let fp: usize = (0..labels.len())
            .filter(|&j| j != i)
            .map(|j| confusion_matrix[j][i])
            .sum();
        let precision = if tp + fp > 0 {
            (tp as f64) / ((tp + fp) as f64) * 100.0
        } else {
            0.0
        };

        // Recall: TP / (TP + FN)
        let fn_sum: usize = (0..labels.len())
            .filter(|&j| j != i)
            .map(|j| confusion_matrix[i][j])
            .sum();
        let recall = if tp + fn_sum > 0 {
            (tp as f64) / ((tp + fn_sum) as f64) * 100.0
        } else {
            0.0
        };

        // F1-Score: 2 * (Precision * Recall) / (Precision + Recall)
        let f1_score = if precision + recall > 0.0 {
            2.0 * (precision * recall) / (precision + recall)
        } else {
            0.0
        };

        println!("{:<12} | {:>9.2}% | {:>9.2}% | {:>9.2}% | {:>10}",
                 labels[i], precision, recall, f1_score, class_total[i]);
    }
    println!("--------------------------\n");
}