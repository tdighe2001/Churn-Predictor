import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import pandas as pd
import numpy as np
import pickle


class ChurnPredictor():
    def __init__(self):
        self.model = None
        self.feature_engineer = None

    def train(self, X_train, y_train, X_val, y_val):
        """
        train xg boost with smart hyperparameters
        """
        scale_pos_weight = (y_train == 0).sum()/(y_train==1).sum()

        #xg boost parameters, tuned for churn prediction
        params = {
            'max_depth': 6,              # Prevent overfitting
            'learning_rate': 0.1,        # Step size
            'n_estimators': 200,         # Number of trees
            'min_child_weight': 1,       # Minimum samples per leaf
            'subsample': 0.8,            # Row sampling
            'colsample_bytree': 0.8,     # Column sampling
            'scale_pos_weight': scale_pos_weight,  # Handle imbalance
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'random_state': 42,
            'early_stopping_rounds' : 20,
            'tree_method': 'hist'        # Faster training
        }
        self.model= xgb.XGBClassifier(**params)

        #train with early stopping
        self.model.fit(X_train, y_train, 
                       eval_set = [(X_val, y_val)],
                       verbose = 10)
        print("\nTraining complete!")
        print(f"Best iteration: {self.model.best_iteration}")
        print(f"Best score: {self.model.best_score:.4f}")
        
        return self
    
    def evaluate(self,X_test, y_test):
        '''
        evaluate mdoel performance
        '''
        y_pred = self.model.predict(X_test)
        y_pred_prob = self.model.predict_proba(X_test)[:, 1]

        auc = roc_auc_score(y_test, y_pred_prob)

        print("\n" + "="*60)
        print("MODEL PERFORMANCE")
        print("="*60)
        print(f"ROC-AUC Score: {auc:.4f}")
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, 
                                   target_names=['Not Churned', 'Churned']))
        
        print("\nConfusion Matrix:")
        cm = confusion_matrix(y_test, y_pred)
        print(cm)
        precision_churn = cm[1,1] / (cm[0,1] + cm[1,1])
        recall_churn = cm[1,1] / (cm[1,0] + cm[1,1])
        
        print("\n" + "="*60)
        print("BUSINESS IMPACT")
        print("="*60)
        print(f"Precision (churned): {precision_churn:.2%}")
        print(f"  → {precision_churn:.2%} of flagged customers will actually churn")
        print(f"Recall (churned): {recall_churn:.2%}")
        print(f"  → Catches {recall_churn:.2%} of customers who will churn")
        
        return {
            'auc': auc,
            'precision': precision_churn,
            'recall': recall_churn
        }
    
    def get_feature_importance(self, feature_names):
        """
        Get top features driving predictions
        """
        importance = self.model.feature_importances_
        
        feature_imp = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False)
        
        return feature_imp
    
    def predict_with_explanation(self, X):
        """
        Predict churn probability
        """
        proba = self.model.predict_proba(X)[:, 1]
        return proba
    
    def save(self, path='/Users/tanisha/Documents/My Projects/churn_prediction/models/churn_model.pkl'):
        """Save model"""
        with open(path, 'wb') as f:
            pickle.dump(self.model, f)
    
    def load(self, path='/Users/tanisha/Documents/My Projects/churn_prediction/models/churn_model.pkl'):
        """Load model"""
        with open(path, 'rb') as f:
            self.model = pickle.load(f)
        return self

if __name__=='__main__':
    from feature_engineering import ChurnFeatureEngineer
    df = pd.read_csv('/Users/tanisha/Documents/My Projects/churn_prediction/data/Telco_Churn.csv')
    fe = ChurnFeatureEngineer()
    X,y = fe.prepare_for_modeling(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
        )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
        )
    
    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")

    #train model
    predictor = ChurnPredictor()
    predictor.train(X_train, y_train, X_val, y_val)
    
    #evaluate
    metrics = predictor.evaluate(X_test, y_test)
    
    #feature importance
    feature_imp = predictor.get_feature_importance(X.columns)
    print("\nTop 10 Most Important Features:")
    print(feature_imp.head(10))
    
     #save
    predictor.save()
    print("\nModel saved!")