# app.py

# --- Import necessary libraries ---
# Core data handling and machine learning libraries
import pandas as pd
import numpy as np
import pickle

# Scikit-learn for model training, preprocessing, and evaluation
from sklearn.model_selection import train_test_split, GridSearchCV, KFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder, MinMaxScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, roc_curve, silhouette_score
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif, RFECV
from sklearn.cluster import KMeans, AgglomerativeClustering

# Data visualization libraries
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
import seaborn as sns

# Define the path to your dataset. This assumes the file is in a 'data' folder.
DATA_PATH = "data/processed.cleveland.data"
OUTPUT_DIR = "results/"

# Define the column names for the dataset, as the raw file has no headers.
COLUMN_NAMES = [
    'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
    'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target'
]

# --- Step 1: Data Preprocessing & Cleaning Class (2.1) ---
class DataPreprocessor:
    """
    Handles all data loading, cleaning, and preprocessing steps.
    """
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.X = None
        self.y = None
        self.preprocessor = None
        self.numerical_features = None
        self.categorical_features = None

    def run(self):
        """Orchestrates the data preprocessing workflow."""
        self.load_data()
        self.preprocess_data()
        self.perform_eda()
        return self.X, self.y

    def load_data(self):
        """Loads the dataset from the specified path."""
        try:
            # Load the data with no header and specified column names
            self.df = pd.read_csv(self.data_path, names=COLUMN_NAMES)
            print("1.1 Data loaded successfully.")
        except FileNotFoundError:
            print(f"Error: The file {self.data_path} was not found.")
            return None

    def preprocess_data(self):
        """
        Performs data cleaning, encoding, and scaling.
        Handles missing values (by dropping for simplicity, but imputation is an option).
        Uses a ColumnTransformer to apply different transformations to different columns.
        """
        if self.df is None:
            print("Data not loaded. Preprocessing skipped.")
            return

        # Replace '?' with NaN and drop rows with any missing values
        self.df = self.df.replace('?', np.nan)
        initial_rows = self.df.shape[0]
        self.df.dropna(inplace=True)
        print(f"1.2 Handled missing values. Dropped {initial_rows - self.df.shape[0]} rows.")

        # Convert columns to appropriate data types
        self.df = self.df.astype(float)

        # Separate features (X) and target (y)
        self.X = self.df.drop('target', axis=1)
        self.y = self.df['target']
        # The target variable is typically 0 (no disease) or 1 (disease). The raw data has values 0-4.
        # Let's convert it to a binary classification problem (0 = no disease, 1 = disease).
        self.y = self.y.apply(lambda x: 1 if x > 0 else 0)

        # Identify numerical and categorical features
        # In this dataset, most are numerical, but some are categorical/discrete
        self.numerical_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
        self.categorical_features = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']

        # Create a preprocessor pipeline with StandardScaler for numerical and OneHotEncoder for categorical
        numerical_transformer = StandardScaler()
        categorical_transformer = OneHotEncoder(handle_unknown='ignore')
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, self.numerical_features),
                ('cat', categorical_transformer, self.categorical_features)
            ],
            remainder='passthrough'
        )
        print("1.3 Data preprocessor pipeline created with StandardScaler and OneHotEncoder.")

    def perform_eda(self):
        """Conducts basic Exploratory Data Analysis and visualizes."""
        if self.df is None:
            return

        print("\n1.4 Performing EDA and creating visualizations...")
        plt.figure(figsize=(12, 10))
        sns.heatmap(self.df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
        plt.title('Correlation Heatmap')
        plt.savefig(OUTPUT_DIR + 'correlation_heatmap.png')
        print("  - Correlation heatmap saved to 'results/correlation_heatmap.png'.")

# --- Step 2: Dimensionality Reduction Class (2.2) ---
class DimensionalityReducer:
    """
    Handles Principal Component Analysis (PCA).
    """
    def __init__(self, X, preprocessor):
        self.X = X
        self.preprocessor = preprocessor
        self.pca = None
        self.X_pca = None

    def run(self, n_components=0.95):
        """Orchestrates the PCA workflow."""
        self.apply_pca(n_components)
        self.visualize_pca_variance()
        return self.X_pca

    def apply_pca(self, n_components):
        """
        Applies PCA to the preprocessed data.
        The full pipeline ensures PCA is applied after scaling.
        """
        print("\n2.1 Applying PCA for dimensionality reduction...")
        pca_pipeline = Pipeline(steps=[('preprocessor', self.preprocessor), ('pca', PCA(n_components=n_components))])
        self.X_pca = pca_pipeline.fit_transform(self.X)
        self.pca = pca_pipeline.named_steps['pca']
        print(f"  - PCA applied. Retained {self.X_pca.shape[1]} components with {self.pca.explained_variance_ratio_.sum():.2%} of variance.")
    
    def visualize_pca_variance(self):
        """Visualizes the explained variance ratio."""
        plt.figure(figsize=(8, 6))
        plt.plot(np.cumsum(self.pca.explained_variance_ratio_))
        plt.xlabel('Number of Components')
        plt.ylabel('Cumulative Explained Variance')
        plt.title('PCA Explained Variance')
        plt.grid()
        plt.savefig(OUTPUT_DIR + 'pca_variance_plot.png')
        print("2.2 - PCA explained variance plot saved to 'results/pca_variance_plot.png'.")

# --- Step 3: Feature Selection Class (2.3) ---
class FeatureSelector:
    """
    Handles feature selection using Feature Importance and RFE.
    """
    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.selected_features_mask = None
        # Use the full preprocessor pipeline from the data preprocessing class
        data_preprocessor = DataPreprocessor(DATA_PATH)
        data_preprocessor.load_data()
        data_preprocessor.preprocess_data()
        self.preprocessor = data_preprocessor.preprocessor

    def run(self):
        """Orchestrates the feature selection workflow."""
        self.select_features_rfe()
        # Transform the original X with the full preprocessor and then select features
        X_transformed = self.preprocessor.fit_transform(self.X)
        return X_transformed[:, self.selected_features_mask]

    def select_features_rfe(self):
        """
        Uses Recursive Feature Elimination (RFE) to select the best features.
        """
        print("\n3.1 Using Recursive Feature Elimination (RFE) to select features...")
        
        # We'll use a RandomForestClassifier as the estimator for RFE
        estimator = RandomForestClassifier(random_state=42)
        rfecv = RFECV(estimator=estimator, step=1, cv=KFold(n_splits=3, shuffle=True, random_state=42), scoring='accuracy')

        # Fit RFE on the transformed data
        X_transformed = self.preprocessor.fit_transform(self.X)
        self.selected_features_mask = rfecv.fit(X_transformed, self.y).support_
        
        print(f"  - RFE selected {np.sum(self.selected_features_mask)} out of {X_transformed.shape[1]} features.")

# --- Step 4: Supervised Learning & Evaluation Class (2.4 & 2.6) ---
class SupervisedLearner:
    """
    Handles supervised model training, evaluation, and hyperparameter tuning.
    """
    def __init__(self, X, y, preprocessor):
        self.X = X
        self.y = y
        self.preprocessor = preprocessor
        self.X_train, self.X_test, self.y_train, self.y_test = None, None, None, None
        self.trained_models = {}
        self.best_model = None
        self.metrics = pd.DataFrame(columns=['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'])

    def run(self):
        """Orchestrates the supervised learning workflow."""
        self.split_data()
        self.train_models()
        self.evaluate_models()
        self.tune_hyperparameters()
        return self.best_model

    def split_data(self, test_size=0.2, random_state=42):
        """Splits the data into training and testing sets."""
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state, stratify=self.y
        )
        print("\n4.1 Data split into training and testing sets.")

    def train_models(self):
        """Trains multiple classification models using a pipeline."""
        print("4.2 Training supervised models...")
        models = {
            'Logistic Regression': LogisticRegression(solver='liblinear', random_state=42),
            'Decision Tree': DecisionTreeClassifier(random_state=42),
            'Random Forest': RandomForestClassifier(random_state=42),
            'SVM': SVC(probability=True, random_state=42)
        }

        for name, model in models.items():
            full_pipeline = Pipeline(steps=[('preprocessor', self.preprocessor), ('classifier', model)])
            print(f"  - Training {name}...")
            full_pipeline.fit(self.X_train, self.y_train)
            self.trained_models[name] = full_pipeline
        print("  - All supervised models trained.")

    def evaluate_models(self):
        """Evaluates all trained models and stores metrics."""
        print("\n4.3 Evaluating models...")
        for name, model in self.trained_models.items():
            y_pred = model.predict(self.X_test)
            y_proba = model.predict_proba(self.X_test)[:, 1] if hasattr(model, 'predict_proba') else [0] * len(self.y_test)
            
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            roc_auc = roc_auc_score(self.y_test, y_proba)
            
            self.metrics = pd.concat([self.metrics, pd.DataFrame([{
                'Model': name,
                'Accuracy': accuracy,
                'Precision': precision,
                'Recall': recall,
                'F1-Score': f1,
                'ROC-AUC': roc_auc
            }])], ignore_index=True)

        print(self.metrics.to_string())
        self.metrics.to_csv(OUTPUT_DIR + 'evaluation_metrics.csv', index=False)
        print("\n- Evaluation metrics saved to 'results/evaluation_metrics.csv'.")
        
    def tune_hyperparameters(self):
        """Performs hyperparameter tuning for the best model."""
        best_base_model_name = self.metrics.loc[self.metrics['Accuracy'].idxmax()]['Model']
        print(f"\n4.4 Starting hyperparameter tuning for {best_base_model_name}...")
        
        # Define parameter grid for the best performing model
        if best_base_model_name == 'Random Forest':
            param_grid = {
                'classifier__n_estimators': [50, 100, 200],
                'classifier__max_depth': [10, 20, None],
            }
        elif best_base_model_name == 'Logistic Regression':
            param_grid = {
                'classifier__C': [0.1, 1, 10],
                'classifier__solver': ['liblinear', 'lbfgs']
            }
        elif best_base_model_name == 'SVM':
            param_grid = {
                'classifier__C': [0.1, 1, 10],
                'classifier__kernel': ['linear', 'rbf']
            }
        else:
            print("  - No tuning grid defined for this model. Skipping.")
            self.best_model = self.trained_models[best_base_model_name]
            return

        # Get the pipeline for the best base model
        full_pipeline = self.trained_models[best_base_model_name]
        grid_search = GridSearchCV(full_pipeline, param_grid, cv=3, scoring='accuracy', n_jobs=-1)
        grid_search.fit(self.X_train, self.y_train)

        self.best_model = grid_search.best_estimator_
        print(f"  - Best parameters for {best_base_model_name}: {grid_search.best_params_}")
        print(f"  - Best accuracy after tuning: {grid_search.best_score_:.4f}")

# --- Step 5: Unsupervised Learning Class (2.5) ---
class UnsupervisedLearner:
    """
    Handles unsupervised learning (K-Means and Hierarchical Clustering).
    """
    def __init__(self, X):
        self.X = X

    def run(self):
        """Orchestrates the unsupervised learning workflow."""
        self.apply_kmeans()
        self.apply_hierarchical_clustering()

    def apply_kmeans(self, n_clusters=2):
        """Applies K-Means clustering and visualizes the elbow method."""
        print("\n5.1 Applying K-Means Clustering...")
        
        # Visualize Elbow Method to determine optimal K
        inertia = []
        for k in range(1, 11):
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(self.X)
            inertia.append(kmeans.inertia_)
        
        plt.figure(figsize=(8, 6))
        plt.plot(range(1, 11), inertia, marker='o')
        plt.xlabel('Number of Clusters (K)')
        plt.ylabel('Inertia')
        plt.title('Elbow Method for K-Means')
        plt.savefig(OUTPUT_DIR + 'kmeans_elbow_plot.png')
        print("  - K-Means Elbow Method plot saved to 'results/kmeans_elbow_plot.png'.")

        # Now apply with a fixed n_clusters
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        kmeans_labels = kmeans.fit_predict(self.X)
        print(f"  - K-Means clustering with {n_clusters} clusters completed.")
        return kmeans_labels

    def apply_hierarchical_clustering(self):
        """Applies Hierarchical Clustering and visualizes a dendrogram."""
        print("\n5.2 Applying Hierarchical Clustering...")
        linked = linkage(self.X, method='ward')
        
        plt.figure(figsize=(10, 7))
        dendrogram(linked, orientation='top', distance_sort='descending', show_leaf_counts=True)
        plt.title('Hierarchical Clustering Dendrogram')
        plt.xlabel('Data points')
        plt.ylabel('Distance')
        plt.savefig(OUTPUT_DIR + 'hierarchical_dendrogram.png')
        print("  - Hierarchical Clustering dendrogram saved to 'results/hierarchical_dendrogram.png'.")
        return linked

# --- Step 6: Model Export Class (2.7) ---
class ModelExporter:
    """
    Handles saving the best trained model to a file.
    """
    def __init__(self, model):
        self.model = model

    def run(self):
        """Orchestrates the model saving workflow."""
        self.save_model()

    def save_model(self, filename="models/final_model.pkl"):
        """Saves the model using pickle."""
        if self.model is None:
            print("No model to save. Please train a model first.")
            return

        try:
            with open(filename, 'wb') as file:
                pickle.dump(self.model, file)
            print(f"\n6.1 Model successfully saved to {filename}")
        except Exception as e:
            print(f"Error saving model: {e}")

# --- Main Execution Block ---
def main():
    """
    Main function to orchestrate the entire workflow.
    """
    print("--- Starting the Heart Disease Prediction project pipeline ---")

    # Ensure output directory exists
    import os
    OUTPUT_DIR = "results/"  # Explicitly define OUTPUT_DIR here
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    
    # Ensure models directory exists
    MODELS_DIR = "models/"
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)


    # 1. Data Preprocessing & Cleaning
    data_pipeline = DataPreprocessor(DATA_PATH)
    X, y = data_pipeline.run()
    if X is None:
        return

    # 2. Dimensionality Reduction (PCA)
    pca_reducer = DimensionalityReducer(X, data_pipeline.preprocessor)
    X_pca = pca_reducer.run()

    # 3. Feature Selection
    feature_selector = FeatureSelector(X, y)
    X_selected = feature_selector.run()

    # 4. Supervised Learning
    # We will use the original X with a pipeline for supervised learning
    supervised_learner = SupervisedLearner(X, y, data_pipeline.preprocessor)
    best_model = supervised_learner.run()

    # 5. Unsupervised Learning (on the full preprocessed dataset)
    X_unsupervised = data_pipeline.preprocessor.fit_transform(X)
    unsupervised_learner = UnsupervisedLearner(X_unsupervised)
    unsupervised_learner.run()
    
    # 6. Model Export & Deployment
    if best_model:
        model_exporter = ModelExporter(best_model)
        model_exporter.run()

    print("\n--- Pipeline execution complete. ---")

if __name__ == "__main__":
    main()
