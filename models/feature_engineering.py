import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler

class ChurnFeatureEngineer():
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()

    def create_features(self, df):
        """
        Create features that predict churn
        """
        df = df.copy()
        #convert totalcharges to numeric
        df.TotalCharges = pd.to_numeric(df.TotalCharges, errors = 'coerce')
        df.TotalCharges = df.TotalCharges.fillna(0)#,inplace=True)

        #feature 1: customer lifetime value
        df['CLV'] = df['tenure']*df['MonthlyCharges']

        #feature 2: charges /mo of tenure
        df['ChaergesPTenureMo'] = df['TotalCharges']/(df['tenure']+1)

        #feature 3: multiple services
        service_cols = ['PhoneService', 'InternetService', 'OnlineSecurity',
                        'OnlineBackup', 'DeviceProtection', 'TechSupport',
                        'StreamingTV', 'StreamingMovies']
        df['NumServices'] = (df[service_cols]=='Yes').sum(axis =1)

        #feature 4: high value customer (top quartile spend)
        df['HighValue'] = (df['MonthlyCharges'] > df['MonthlyCharges'].quantile(0.75)).astype(int)

        '''
        #5:  New customer (tenure < 6 months)
        df['IsNewCustomer'] = (df['tenure'] < 6).astype(int)
        
        #6: Month-to-month contract risk
        df['MonthToMonth'] = (df['Contract'] == 'Month-to-month').astype(int)
        
        #7: Paperless + Auto payment (engaged customer)
        df['IsEngaged'] = ((df['PaperlessBilling'] == 'Yes') & 
                          (df['PaymentMethod'].str.contains('automatic'))).astype(int)
                          '''
        return df
    
    def encode_categorical(self,df,fit=True):
        '''
        encode categorical values
        '''
        df = df.copy()

        categorical_cols = df.select_dtypes(include=['object']).columns
        categorical_cols = [col for col in categorical_cols if col != 'customerID']

        for col in categorical_cols:
            if fit:
                self.label_encoders[col] = LabelEncoder()
                df[col] = self.label_encoders[col].fit_transform(df[col].astype(str))
            else:
                df[col] = self.label_encoders[col].transform(df[col].astype(str))
        return df
    

    def prepare_for_modeling(self,df,target_col="Churn",fit =True):
        '''
        full pipeline (features + encoding)
        '''

        df = self.create_features(df)

        if target_col in df.columns:
            y = df[target_col].map({"Yes":1,"No":0})
            df = df.drop(target_col, axis = 1)
        else:
            y = None
        
        if 'customerID' in df.columns:
            df = df.drop('customerID', axis=1)

        df = self.encode_categorical(df, fit=fit)
        numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges',
                          'CLV', 'ChaergesPTenureMo']
        if fit:
            df[numerical_cols] = self.scaler.fit_transform(df[numerical_cols])
        else:
            df[numerical_cols] = self.scaler.transform(df[numerical_cols])
        return df,y

#Test it
if __name__ == "__main__":
    df = pd.read_csv('/Users/tanisha/Documents/My Projects/churn_prediction/data/telco_churn.csv')
    
    fe = ChurnFeatureEngineer()
    X, y = fe.prepare_for_modeling(df)
    
    print("Features shape:", X.shape)
    print("Target distribution:", y.value_counts())
    print("\nFeature names:")
    print(X.columns.tolist())