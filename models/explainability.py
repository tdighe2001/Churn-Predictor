import shap
import matplotlib.pyplot as plt
import pandas as pd


class ChurnExplainer:
    def __init__(self, model, X_train):
        '''
        initialize SHAP explainer
        SHAP = SHapley Additive exPlanations
        Shows how each feature contributes to prediction
        '''

        self.explainer = shap.TreeExplainer(model)
        #calculate SHAP values for training set
        self.X_train = X_train
        self.shap_values_train = None #self.explainer.shap_values(X_train)
        print("Explainer ready!")
        

    def explain_prediction(self, X_sample, feature_names):
    
        #shap_values = self.explainer.shap_values(X_array)
        shap_values = self.explainer.shap_values(X_sample)
        shap_vals = shap_values[0]  # Now it's (23,)
        
        # Get feature values
        feature_vals = X_sample.iloc[0].values
        #feature_vals = X_sample.iloc[0].values if hasattr(X_sample, 'iloc') else X_sample[0]
        
        explanation = pd.DataFrame({
            'feature': feature_names,
            'value': feature_vals,
            'shap_value': shap_vals,
            'impact': ['Increases churn ⬆' if sv > 0 else 'Decreases churn ⬇' 
                      for sv in shap_vals]
        }).sort_values('shap_value', key=abs, ascending=False)
        
        return explanation
    
    def plot_summary(self, save_path='/Users/tanisha/Documents/My Projects/churn_prediction/models/shap_summary.png'):
        """
        Plot overall feature importance
        """
        # Compute SHAP values only when needed
        if self.shap_values_train is None:
            print("Computing SHAP values for summary plot...")
            shap_explanation = self.explainer(self.X_train)
            self.shap_values_train = shap_explanation.values
        
        plt.figure(figsize=(10, 8))
        shap.summary_plot(
            self.shap_values_train, 
            self.X_train,
            show=False
        )
        plt.tight_layout()
        plt.savefig(save_path)
        print(f"Summary plot saved to {save_path}")

    def plot_waterfall(self,X_sample, save_path = '/Users/tanisha/Documents/My Projects/churn_prediction/models/shap_waterfall.png'):
        '''
        waterfall plot for single prediciton
        shows step by step how features contribute
        '''
        shap_values = self.explainer(X_sample)
        plt.figure(figsize=(10,6))
        shap.plots.waterfall(shap_values[0], show = False)
        plt.tight_layout()
        plt.savefig(save_path)
        print(f'waterfall plot saved to {save_path}')

if __name__ =='__main__':
    import pickle
    from feature_engineering import ChurnFeatureEngineer
    with open('/Users/tanisha/Documents/My Projects/churn_prediction/models/churn_model.pkl','rb') as f:
        model = pickle.load(f)
    
    df = pd.read_csv('/Users/tanisha/Documents/My Projects/churn_prediction/data/Telco_Churn.csv')
    fe = ChurnFeatureEngineer()
    X,y = fe.prepare_for_modeling(df)
    

    explainer = ChurnExplainer(model,X[:1000])
    explainer.plot_summary()

    high_risk_sample = X[model.predict_proba(X)[:, 1] > 0.7].head(1)
    print(high_risk_sample.columns)
    explanation = explainer.explain_prediction(high_risk_sample, X.columns)
    print("\nWhy this customer is high-risk:")
    print(explanation.head(10))
    
    explainer.plot_waterfall(high_risk_sample)


