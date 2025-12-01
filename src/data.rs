use burn::data::dataloader::batcher::Batcher;
use burn::data::dataset::InMemDataset;
use burn::tensor::backend::Backend;
use burn::tensor::{Int, Tensor};
use glob::glob;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

// --- 1. JSONのパース用 (変更なし) ---
#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
struct BevFeatureData {
    density_map: Vec<Vec<f32>>,
    max_height_map: Vec<Vec<f32>>,
    mean_height_map: Vec<Vec<f32>>,
    variance_height_map: Vec<Vec<f32>>,
    variance_x_map: Vec<Vec<f32>>,
    variance_y_map: Vec<Vec<f32>>,
    covariance_xy_map: Vec<Vec<f32>>,
}

// --- 2. 1アイテムの定義 (変更なし) ---
#[derive(Debug, Clone)]
pub struct BevItem<B: Backend> {
    pub features: Tensor<B, 3>, // [4, 48, 48]
    pub label: Tensor<B, 1, Int>, // [1]
}

// --- 3. バッチ (Batch) の定義 (新規) ---
#[derive(Debug, Clone)]
pub struct BevBatch<B: Backend> {
    pub features: Tensor<B, 4>, // [Batch, 4, 48, 48]
    pub labels: Tensor<B, 1, Int>, // [Batch]
}

// --- 4. バッチャー (Batcher) の定義 (新規) ---
#[derive(Debug, Clone, Default)]
pub struct BevBatcher<B: Backend> {
    _backend: std::marker::PhantomData<B>,
}

impl<B: Backend> BevBatcher<B> {
    pub fn new() -> Self {
        Self {
            _backend: std::marker::PhantomData,
        }
    }
}

// Batcher トレイトの実装
impl<B: Backend> Batcher<B, BevItem<B>, BevBatch<B>> for BevBatcher<B> {
    fn batch(&self, items: Vec<BevItem<B>>, device: &B::Device) -> BevBatch<B> {
        // [4, 48, 48] のテンソルのVecをスタックし、[B, 4, 48, 48] のテンソル1つに
        let features = Tensor::stack(
            items.iter().map(|item| item.features.clone()).collect(),
            0,
        )
        .to_device(device); // デバイスに転送

        // [1] の Int テンソルの Vec を連結し、[B] のテンソル1つに
        let labels = Tensor::cat(
            items.iter().map(|item| item.label.clone()).collect(),
            0,
        )
        .to_device(device); // デバイスに転送

        BevBatch { features, labels }
    }
}

// --- 5. JSON -> BevItem (変更あり: `Data` を use) ---

pub fn load_bev_item<B: Backend>(
    path: &Path,
    label_val: i64,
    device: &B::Device,
) -> Result<BevItem<B>, Box<dyn std::error::Error>> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    let parsed_data: BevFeatureData = serde_json::from_reader(reader)?;

    let h = parsed_data.density_map.len();
    if h == 0 {
        return Err("Empty density map".into());
    }
    let w = parsed_data.density_map[0].len();

    let map1_flat: Vec<f32> = parsed_data.density_map.into_iter().flatten().collect();
    let map1_tensor = Tensor::<B, 1>::from_floats(map1_flat.as_slice(), device).reshape([h, w]);

    let map2_flat: Vec<f32> = parsed_data.max_height_map.into_iter().flatten().collect();
    let map2_tensor = Tensor::<B, 1>::from_floats(map2_flat.as_slice(), device).reshape([h, w]);

    let map3_flat: Vec<f32> = parsed_data.mean_height_map.into_iter().flatten().collect();
    let map3_tensor = Tensor::<B, 1>::from_floats(map3_flat.as_slice(), device).reshape([h, w]);

    let map4_flat: Vec<f32> = parsed_data.variance_height_map.into_iter().flatten().collect();
    let map4_tensor = Tensor::<B, 1>::from_floats(map4_flat.as_slice(), device).reshape([h, w]);

    let map5_flat: Vec<f32> = parsed_data.variance_x_map.into_iter().flatten().collect();
    let map5_tensor = Tensor::<B, 1>::from_floats(map5_flat.as_slice(), device).reshape([h, w]);

    let map6_flat: Vec<f32> = parsed_data.variance_y_map.into_iter().flatten().collect();
    let map6_tensor = Tensor::<B, 1>::from_floats(map6_flat.as_slice(), device).reshape([h, w]);

    let map7_flat: Vec<f32> = parsed_data.covariance_xy_map.into_iter().flatten().collect();
    let map7_tensor = Tensor::<B, 1>::from_floats(map7_flat.as_slice(), device).reshape([h, w]);

    // 4. 4つの 2Dテンソルをスタック
    let features = Tensor::stack(vec![map1_tensor, map2_tensor, map3_tensor, map4_tensor, map5_tensor, map6_tensor, map7_tensor], 0);

    let label = Tensor::<B, 1, Int>::from_ints([label_val as i32], device);

    Ok(BevItem { features, label })
}

// --- 6. Dataset作成 (変更なし) ---
pub fn create_dataset<B: Backend>(
    data_directory: &str,
    device: &B::Device,
) -> InMemDataset<BevItem<B>> {
    let mut label_map = HashMap::new();
    label_map.insert("person", 0_i64);
    label_map.insert("box_person", 1_i64);
    label_map.insert("other", 2_i64);

    let mut items = Vec::new();

    for (dir_name, label) in label_map.iter() {
        let search_path = PathBuf::from(data_directory)
            .join(dir_name)
            .join("**")
            .join("*.json");

        let search_path_str = match search_path.to_str() {
            Some(s) => s,
            None => {
                eprintln!("Invalid path: {:?}", search_path);
                continue;
            }
        };

        for entry in glob(search_path_str).expect("Failed to read glob pattern") {
            match entry {
                Ok(path) => {
                    match load_bev_item(&path, *label, device) {
                        Ok(item) => items.push(item),
                        Err(e) => eprintln!("Failed to load {:?}: {}", path, e),
                    }
                }
                Err(e) => eprintln!("Glob error: {}", e),
            }
        }
    }
    InMemDataset::new(items)
}