# CUSTOMER-CHURN-PREDICTION-AND-MARKET-BASKET-ANALYSIS
Customer Churn Prediction and Market Basket Analysis
📌 Project Overview
This project uses machine learning and market basket analysis to study
e-commerce customer behavior. It predicts whether a customer is likely
to churn and identifies product-category purchasing patterns using
association rules.

The project is implemented in Python using a Jupyter Notebook and the
Kaggle e-commerce customer behavior dataset.
🎯 Project Objectives
- Analyze customer purchasing behavior.
- Explore customer churn patterns.
- Prepare and transform data for machine learning.
- Predict customer churn using classification algorithms.
- Segment customers using K-Means clustering.
- Discover product-category associations using the Apriori algorithm.
- Evaluate and compare model performance.
📂 Dataset
Dataset: E-commerce Customer Behavior
Analysis

The dataset is downloaded in the notebook using kagglehub.

The notebook uses fields including:
- Customer ID
- Purchase Date
- Product Category
- Product Price
- Quantity
- Total Purchase Amount
- Payment Method
- Customer Age
- Returns
- Gender
- Churn
🛠️ Technologies and Libraries
- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- MLxtend
- KaggleHub
- Joblib
⚙️ Project Workflow
1. Data Loading
Download and load the e-commerce dataset using KaggleHub.
2. Data Cleaning
- Check missing values.
- Fill missing values in the Returns column using its mean.
- Check duplicate records.
- Review descriptive statistics.
3. Exploratory Data Analysis (EDA)
Visualize and analyze: - Churn distribution - Gender-wise churn -
Payment methods - Customer age distribution by churn - Purchases by
product category - Total purchase amount and churn - Correlation between
selected numerical features
4. Data Preprocessing and Feature Engineering
- Encode categorical columns using LabelEncoder.
- Create Average Price and Return_Flag features.
- Encode product category for the classification model.
- Scale input features for K-Means clustering.
5. Customer Churn Prediction
The target variable is Churn.

The notebook uses these input features: - Customer Age - Product Price -
Quantity - Product_Category_Code

The data is split into training and testing sets using an 80:20 ratio
(test_size=0.2) and random_state=42.

Classification algorithms: - Decision Tree Classifier - Random Forest
Classifier
6. Customer Segmentation -- K-Means
K-Means is applied to the scaled input features with 3 clusters to
group customers based on their characteristics.
7. Market Basket Analysis -- Apriori
- Convert customer product categories into a basket format.
- Find frequent itemsets using the Apriori algorithm
  (min_support=0.001).
- Generate association rules using confidence with a minimum threshold
  of 0.5.
- Examine support, confidence, and lift.
- Save the association rules to apriori_rules.csv.
8. Model Evaluation
Evaluate the classification models using: - Accuracy - Confusion
Matrix - Classification Report - 5-fold cross-validation for the
Decision Tree model
📊 Results
The results below are taken from the notebook's final model comparison
output.

  Algorithm                       Result
  Decision Tree          69.04% Accuracy
Random Forest          71.99% Accuracy
K-Means                     3 Clusters
Apriori           31 Association Rules

Note: K-Means and Apriori are unsupervised pattern-discovery
techniques, so their results are reported as clusters and association
rules rather than classification accuracy.
📦 Installation
Install the required libraries:
pip install pandas numpy matplotlib seaborn scikit-learn mlxtend kagglehub joblib jupyter
▶️ How to Run
1. Clone or download this repository.
2. Open the project folder.
3. Install the required libraries.
4. Start Jupyter Notebook:
   jupyter notebook
5. Open
   Customer Churn Prediction and Market Basket Analysis(1).ipynb.
6. Run the notebook cells from top to bottom.
7. The notebook downloads the dataset through KaggleHub. If KaggleHub
   requests authentication, configure your Kaggle access as required by
   KaggleHub.
💾 Generated Files
After running the relevant notebook cells, the project saves:
- decision_tree_model.pkl -- trained Decision Tree model.
- apriori_rules.csv -- generated Apriori association rules.
📁 Suggested Repository Structure
Customer-Churn-Prediction-and-Market-Basket-Analysis/
│
├── Customer Churn Prediction and Market Basket Analysis(1).ipynb
├── decision_tree_model.pkl
├── apriori_rules.csv
└── README.md
The model and CSV files are generated when the corresponding notebook
cells are executed. They do not need to be present before the first run.
🔮 Conclusion
This project combines customer churn prediction, customer segmentation,
and market basket analysis to understand e-commerce customer behavior.
Decision Tree and Random Forest are used for churn classification,
K-Means groups customers into three clusters, and Apriori discovers
product-category association rules.
👨‍💻 Author
Project: Customer Churn Prediction and Market Basket Analysis
