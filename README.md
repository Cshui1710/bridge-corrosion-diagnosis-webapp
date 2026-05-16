# 橋梁構造物の錆損傷度検出モデルとWeb診断ツールの開発

## ホーム画面

![Home Screen](images/home2.png)

---

## 概要

本研究では、橋梁画像をアップロードするだけで錆損傷を検出・数値化し、修繕タイミングの判断を支援するWeb診断ツールの開発を行いました。

AIによるセマンティックセグメンテーションを用いて橋梁表面の腐食領域を推定し、損傷度を可視化するとともに、WDSスコアによる定量評価を実現しています。

また、静止画診断だけでなく、動画診断やリアルタイム診断にも対応可能な構成となっています。

---

## 主な機能

- 橋梁画像のアップロード診断
- 錆損傷領域のセグメンテーション
- オーバーレイによる損傷可視化
    - 赤：軽度腐食
    - 緑：中度損傷
    - 黄：重度損傷
- WDSスコアによる損傷度数値化
- 損傷レベル分類
- 診断履歴表示
- 動画診断 / リアルタイム診断対応

---

## 使用技術

### AI / Image Processing
- PyTorch
- SegFormer
- OpenCV
- Albumentations

### Web
- FastAPI
- HTML
- CSS
- JavaScript
- Bootstrap
- WebSocket

### Others
- CUDA
- imageio

---

## Proposed Model（SegFormer-based）

50種類以上のモデル構成や特徴強調モジュールを比較・検証し、その結果をもとに独自モデルを構築しました。

本モデルでは、SegFormerをベースに複数の特徴抽出・文脈強調手法を組み合わせることで、橋梁腐食領域の高精度な推定を目指しました。

### モデル構成図

![Model Architecture](images/model_architecture.png)

---

## WDS（Weighted Damage Score）

本研究では、腐食損傷を定量評価するために WDS（Weighted Damage Score）を用いています。

WDSは各損傷レベルの割合に重みを掛け合わせることで算出し、橋梁全体の損傷度を数値化します。

![WDS Formula](images/wds_formula.png)

---

## 損傷レベル分類

推定結果から算出したWDSスコアをもとに、橋梁の損傷レベルを分類しています。

![Damage Level](images/damage_level2.png)

---

## システムイメージ

### 画像アップロード画面

![Upload Screen](images/upload.png)

### 推論結果

![Inference Result](images/result.png)

### 診断履歴画面

![History Screen](images/history.png)

---



## 開発背景

近年、橋梁インフラの老朽化が進む中、点検業務の効率化や定量的な損傷評価の重要性が高まっています。

しかし、従来の点検では目視確認に依存する部分も多く、点検者ごとの差異や作業負担が課題となっています。

そこで本研究では、AIを用いて橋梁の錆損傷を自動検出し、定量的な評価を行うことで、維持管理支援への活用を目指しました。

---

## 今後の展望

- 推論精度のさらなる向上
- 実環境データへの対応強化
- 軽量化による高速推論
- 点検支援システムへの実運用展開