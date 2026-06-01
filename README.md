# Car Price Segment Classification — Vietnam Used Car Market

Classify used cars into 5 price segments using data scraped from [bonbanh.com](https://bonbanh.com).
Full pipeline: web scraping → cleaning → OHE + scaling → PCA → SVM classification.

**Dataset:** ~30,490 listings scraped Oct 2025 (bonbanh.com). Data excluded — not redistributable.  
**Features:** production year, km driven, body type, fuel type, origin, transmission, brand, model.

## Price Segments
| Label | Segment | Price Range |
|-------|---------|-------------|
| 0 | Budget | < 500M VND |
| 1 | Mid-range | 500M – 1B VND |
| 2 | Upper-mid | 1B – 1.6B VND |
| 3 | Premium | 1.6B – 2.3B VND |
| 4 | Luxury | > 2.3B VND |

## Results (on real data)
| Metric | Score |
|--------|-------|
| Accuracy | **88.7%** |
| Macro Recall | 84.9% |
| Macro F1 | **84.9%** |

Dimensionality reduction: OHE expands features to **590 dims** → PCA reduces to **84 dims** (95% variance retained).

![EDA Overview](results/eda_overview.png)
![Model Results](results/model_comparison.png)
![PCA Variance](results/pca_variance.png)

## Run
```bash
pip install -r requirements.txt
python car_price_classification.py
```
If `data/cars_full.csv` is absent, the script auto-generates synthetic demo data to reproduce the pipeline.
Output: plots saved to `results/`.
