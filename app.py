# House Price Prediction Project
# Complete implementation with data processing, model building, and Streamlit interface

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
import pickle
import os
from datetime import datetime

# Set page configuration
st.set_page_config(
    page_title="House Price Prediction App",
    page_icon="🏠",
    layout="wide"
)

# App title and description
st.title("House Price Prediction App")
st.markdown("""
This application predicts house prices based on various features like area, number of bedrooms, 
location, etc. Use the sidebar to navigate through different sections of the app.
""")

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Data Upload & Exploration", "Model Training", "Prediction"])

# Function to load data
@st.cache_data
def load_data(file):
    if file.name.endswith('.csv'):
        data = pd.read_csv(file)
    elif file.name.endswith(('.xls', '.xlsx')):
        data = pd.read_excel(file)
    else:
        st.error("Unsupported file format. Please upload a CSV or Excel file.")
        return None
    return data

# Function to save model
def save_model(model, preprocessor):
    # Create models directory if it doesn't exist
    if not os.path.exists('models'):
        os.makedirs('models')
    
    # Save model and preprocessor with timestamp
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with open(f'models/house_price_model_{timestamp}.pkl', 'wb') as f:
        pickle.dump(model, f)
    with open(f'models/preprocessor_{timestamp}.pkl', 'wb') as f:
        pickle.dump(preprocessor, f)
    
    return timestamp

# Function to load model
def load_saved_model(model_timestamp):
    try:
        with open(f'models/house_price_model_{model_timestamp}.pkl', 'rb') as f:
            model = pickle.load(f)
        with open(f'models/preprocessor_{model_timestamp}.pkl', 'rb') as f:
            preprocessor = pickle.load(f)
        return model, preprocessor
    except FileNotFoundError:
        st.error("Model files not found. Please train the model first.")
        return None, None

# Data upload and exploration page
if page == "Data Upload & Exploration":
    st.header("Data Upload & Exploration")
    
    # Upload data file
    uploaded_file = st.file_uploader("Upload your dataset (CSV or Excel)", type=["csv", "xlsx", "xls"])
    
    if uploaded_file is not None:
        # Load data
        df = load_data(uploaded_file)
        
        if df is not None:
            # Display data info
            st.subheader("Dataset Overview")
            st.write(f"Shape of dataset: {df.shape[0]} rows and {df.shape[1]} columns")
            
            # Display first few rows
            st.subheader("First 5 rows of data")
            st.dataframe(df.head())
            
            # Data summary
            st.subheader("Data Summary")
            st.write(df.describe())
            
            # Check for missing values
            st.subheader("Missing Values")
            missing_data = df.isnull().sum()
            missing_percent = (missing_data / len(df)) * 100
            missing_df = pd.DataFrame({
                'Missing Values': missing_data,
                'Percentage (%)': missing_percent
            })
            st.dataframe(missing_df)
            
            # Data visualization
            st.subheader("Data Visualization")
            
            # Select target variable
            target_col = st.selectbox("Select the target variable (house price)", df.columns.tolist())
            
            if target_col:
                # Distribution of target variable
                st.write("Distribution of House Prices")
                fig, ax = plt.subplots(figsize=(10, 6))
                sns.histplot(df[target_col], kde=True, ax=ax)
                st.pyplot(fig)
                
                # Correlation heatmap
                st.write("Correlation Heatmap")
                numeric_df = df.select_dtypes(include=['number'])
                corr = numeric_df.corr()
                fig, ax = plt.subplots(figsize=(12, 8))
                sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
                st.pyplot(fig)
                
                # Store the dataframe and target variable in session state
                st.session_state['data'] = df
                st.session_state['target'] = target_col
                
                st.success("Data exploration completed. Navigate to 'Model Training' section to train the model.")
    else:
        # Use sample data if no file is uploaded
        if st.button("Use Sample Data"):
            # Generate sample data
            np.random.seed(42)
            n_samples = 1000
            
            # Create synthetic data
            area = np.random.randint(500, 5000, n_samples)
            bedrooms = np.random.randint(1, 6, n_samples)
            bathrooms = np.random.randint(1, 4, n_samples)
            
            # Add some correlation between features and price
            base_price = 100000 + 100 * area + 25000 * bedrooms + 35000 * bathrooms
            
            # Add noise to price
            price = base_price + np.random.normal(0, 50000, n_samples)
            
            # Create locations and property types
            locations = np.random.choice(['Urban', 'Suburban', 'Rural'], n_samples)
            property_types = np.random.choice(['Single Family', 'Townhouse', 'Condo', 'Apartment'], n_samples)
            
            # Age of the property (years)
            age = np.random.randint(0, 50, n_samples)
            
            # Combine all features into a dataframe
            df = pd.DataFrame({
                'area': area,
                'bedrooms': bedrooms,
                'bathrooms': bathrooms,
                'age': age,
                'location': locations,
                'property_type': property_types,
                'price': price
            })
            
            st.session_state['data'] = df
            st.session_state['target'] = 'price'
            
            # Display data info
            st.subheader("Sample Dataset Overview")
            st.write(f"Shape of dataset: {df.shape[0]} rows and {df.shape[1]} columns")
            
            # Display first few rows
            st.subheader("First 5 rows of data")
            st.dataframe(df.head())
            
            st.success("Sample data loaded. Navigate to 'Model Training' section to train the model.")

# Model training page
elif page == "Model Training":
    st.header("Model Training")
    
    # Check if data is loaded
    if 'data' not in st.session_state or 'target' not in st.session_state:
        st.warning("Please upload data first in the 'Data Upload & Exploration' section.")
    else:
        df = st.session_state['data']
        target_col = st.session_state['target']
        
        # Feature selection
        st.subheader("Feature Selection")
        st.write("Select features to include in the model:")
        
        # Exclude target column from features
        available_features = [col for col in df.columns if col != target_col]
        selected_features = st.multiselect("Select features", available_features, default=available_features)
        
        if not selected_features:
            st.warning("Please select at least one feature.")
        else:
            # Split data
            st.subheader("Model Configuration")
            
            # Model parameters
            test_size = st.slider("Test set size (%)", 10, 40, 20) / 100
            random_state = st.slider("Random seed", 0, 100, 42)
            
            # Model selection
            model_name = st.selectbox("Select Model", 
                                     ["Linear Regression", "Ridge Regression", "Lasso Regression", 
                                      "Random Forest", "Gradient Boosting"])
            
            # Model specific parameters
            if model_name == "Ridge Regression":
                alpha = st.slider("Alpha (regularization strength)", 0.01, 10.0, 1.0)
            elif model_name == "Lasso Regression":
                alpha = st.slider("Alpha (regularization strength)", 0.01, 10.0, 1.0)
            elif model_name == "Random Forest":
                n_estimators = st.slider("Number of trees", 10, 200, 100)
                max_depth = st.slider("Maximum depth", 3, 20, 10)
            elif model_name == "Gradient Boosting":
                n_estimators = st.slider("Number of boosting stages", 10, 200, 100)
                learning_rate = st.slider("Learning rate", 0.01, 0.5, 0.1)
            
            # Train model button
            if st.button("Train Model"):
                # Display progress
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Prepare data
                X = df[selected_features]
                y = df[target_col]
                
                status_text.text("Splitting data into train and test sets...")
                progress_bar.progress(10)
                
                # Split data
                X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state)
                
                status_text.text("Identifying numerical and categorical features...")
                progress_bar.progress(20)
                
                # Identify numerical and categorical features
                numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
                categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
                
                # Create preprocessing pipelines
                numeric_transformer = Pipeline(steps=[
                    ('imputer', SimpleImputer(strategy='median')),
                    ('scaler', StandardScaler())
                ])
                
                categorical_transformer = Pipeline(steps=[
                    ('imputer', SimpleImputer(strategy='most_frequent')),
                    ('onehot', OneHotEncoder(handle_unknown='ignore'))
                ])
                
                # ColumnTransformer
                preprocessor = ColumnTransformer(
                    transformers=[
                        ('num', numeric_transformer, numeric_features),
                        ('cat', categorical_transformer, categorical_features)
                    ]
                )
                
                status_text.text("Selecting and configuring model...")
                progress_bar.progress(40)
                
                # Create model
                if model_name == "Linear Regression":
                    model = LinearRegression()
                elif model_name == "Ridge Regression":
                    model = Ridge(alpha=alpha)
                elif model_name == "Lasso Regression":
                    model = Lasso(alpha=alpha)
                elif model_name == "Random Forest":
                    model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=random_state)
                elif model_name == "Gradient Boosting":
                    model = GradientBoostingRegressor(n_estimators=n_estimators, learning_rate=learning_rate, random_state=random_state)
                
                # Create pipeline
                pipeline = Pipeline(steps=[
                    ('preprocessor', preprocessor),
                    ('model', model)
                ])
                
                status_text.text("Training model...")
                progress_bar.progress(60)
                
                # Train model
                pipeline.fit(X_train, y_train)
                
                status_text.text("Evaluating model...")
                progress_bar.progress(80)
                
                # Make predictions
                y_pred = pipeline.predict(X_test)
                
                # Evaluate model
                mse = mean_squared_error(y_test, y_pred)
                rmse = np.sqrt(mse)
                r2 = r2_score(y_test, y_pred)
                
                # Save model
                status_text.text("Saving model...")
                progress_bar.progress(90)
                
                timestamp = save_model(pipeline, preprocessor)
                
                # Store model info in session state
                st.session_state['model_timestamp'] = timestamp
                st.session_state['selected_features'] = selected_features
                
                progress_bar.progress(100)
                status_text.text("Model training completed!")
                
                # Display evaluation metrics
                st.subheader("Model Evaluation")
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Mean Squared Error", f"{mse:.2f}")
                with col2:
                    st.metric("Root Mean Squared Error", f"{rmse:.2f}")
                with col3:
                    st.metric("R² Score", f"{r2:.4f}")
                
                # Plot actual vs predicted
                st.subheader("Actual vs. Predicted Prices")
                fig, ax = plt.subplots(figsize=(10, 6))
                plt.scatter(y_test, y_pred, alpha=0.5)
                plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
                plt.xlabel('Actual Prices')
                plt.ylabel('Predicted Prices')
                plt.title('Actual vs. Predicted House Prices')
                st.pyplot(fig)
                
                # Feature importance (for tree-based models)
                if model_name in ["Random Forest", "Gradient Boosting"]:
                    st.subheader("Feature Importance")
                    
                    # Get feature names after preprocessing
                    feature_names = []
                    
                    # For numeric features, keep the same names
                    if numeric_features:
                        feature_names.extend(numeric_features)
                    
                    # For categorical features, get all one-hot encoded column names
                    if categorical_features:
                        encoder = pipeline.named_steps['preprocessor'].transformers_[1][1].named_steps['onehot']
                        # Get categories for each categorical feature
                        for i, cat_feat in enumerate(categorical_features):
                            categories = encoder.categories_[i]
                            for category in categories:
                                feature_names.append(f"{cat_feat}_{category}")
                    
                    # Get feature importances
                    importances = pipeline.named_steps['model'].feature_importances_
                    
                    # Create DataFrame for feature importance
                    if len(feature_names) == len(importances):
                        importance_df = pd.DataFrame({
                            'Feature': feature_names, 
                            'Importance': importances
                        }).sort_values('Importance', ascending=False)
                        
                        # Plot feature importance
                        fig, ax = plt.subplots(figsize=(10, 6))
                        sns.barplot(x='Importance', y='Feature', data=importance_df.head(15), ax=ax)
                        plt.title('Feature Importance')
                        st.pyplot(fig)
                    else:
                        st.warning("Feature importance visualization not available due to preprocessing complexity.")
                
                st.success(f"Model trained and saved successfully! Navigate to 'Prediction' section to use the model.")

# Prediction page
elif page == "Prediction":
    st.header("House Price Prediction")
    
    if 'model_timestamp' not in st.session_state:
        st.warning("No trained model found. Please go to 'Model Training' section to train a model first.")
    else:
        # Load the trained model
        model_timestamp = st.session_state['model_timestamp']
        model, preprocessor = load_saved_model(model_timestamp)
        
        if model is not None:
            st.subheader("Enter House Details")
            
            # Get the features used in training
            selected_features = st.session_state['selected_features']
            
            # Create input form
            input_data = {}
            
            # Dynamically create input fields based on selected features
            col1, col2 = st.columns(2)
            
            with col1:
                # Create first half of input fields
                for i, feature in enumerate(selected_features[:len(selected_features)//2 + len(selected_features)%2]):
                    # Check the data type of the feature in the original dataset
                    if st.session_state['data'][feature].dtype in ['int64', 'float64']:
                        # For numerical features
                        min_val = float(st.session_state['data'][feature].min())
                        max_val = float(st.session_state['data'][feature].max())
                        mean_val = float(st.session_state['data'][feature].mean())
                        
                        # Use number input for numerical features
                        if st.session_state['data'][feature].dtype == 'int64':
                            input_data[feature] = st.number_input(
                                f"{feature.capitalize()}", 
                                min_value=int(min_val), 
                                max_value=int(max_val), 
                                value=int(mean_val),
                                step=1
                            )
                        else:
                            input_data[feature] = st.number_input(
                                f"{feature.capitalize()}", 
                                min_value=min_val, 
                                max_value=max_val, 
                                value=mean_val,
                                format="%.2f"
                            )
                    else:
                        # For categorical features
                        options = st.session_state['data'][feature].unique().tolist()
                        input_data[feature] = st.selectbox(f"{feature.capitalize()}", options)
            
            with col2:
                # Create second half of input fields
                for i, feature in enumerate(selected_features[len(selected_features)//2 + len(selected_features)%2:]):
                    # Check the data type of the feature in the original dataset
                    if st.session_state['data'][feature].dtype in ['int64', 'float64']:
                        # For numerical features
                        min_val = float(st.session_state['data'][feature].min())
                        max_val = float(st.session_state['data'][feature].max())
                        mean_val = float(st.session_state['data'][feature].mean())
                        
                        # Use number input for numerical features
                        if st.session_state['data'][feature].dtype == 'int64':
                            input_data[feature] = st.number_input(
                                f"{feature.capitalize()}", 
                                min_value=int(min_val), 
                                max_value=int(max_val), 
                                value=int(mean_val),
                                step=1,
                                key=f"col2_{feature}"  # Add key to avoid duplicate widget error
                            )
                        else:
                            input_data[feature] = st.number_input(
                                f"{feature.capitalize()}", 
                                min_value=min_val, 
                                max_value=max_val, 
                                value=mean_val,
                                format="%.2f",
                                key=f"col2_{feature}"  # Add key to avoid duplicate widget error
                            )
                    else:
                        # For categorical features
                        options = st.session_state['data'][feature].unique().tolist()
                        input_data[feature] = st.selectbox(
                            f"{feature.capitalize()}", 
                            options,
                            key=f"col2_{feature}"  # Add key to avoid duplicate widget error
                        )
            
            # Predict button
            if st.button("Predict Price"):
                # Create a dataframe from input data
                input_df = pd.DataFrame([input_data])
                
                # Make prediction
                prediction = model.predict(input_df)
                
                # Display prediction
                st.subheader("Prediction Result")
                st.metric("Predicted House Price", f"${prediction[0]:,.2f}")
                
                # Store prediction history in session state if it doesn't exist
                if 'prediction_history' not in st.session_state:
                    st.session_state['prediction_history'] = []
                
                # Add current prediction to history
                current_pred = {
                    'Timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    'Input': input_data,
                    'Predicted Price': f"${prediction[0]:,.2f}"
                }
                st.session_state['prediction_history'].append(current_pred)
            
            # Show prediction history
            if 'prediction_history' in st.session_state and st.session_state['prediction_history']:
                st.subheader("Prediction History")
                
                # Create a table of prediction history
                history_table = []
                for i, pred in enumerate(st.session_state['prediction_history']):
                    row = {
                        'Prediction #': i + 1,
                        'Timestamp': pred['Timestamp'],
                        'Predicted Price': pred['Predicted Price']
                    }
                    # Add the most important features (limit to 3 to avoid clutter)
                    important_features = list(pred['Input'].keys())[:3]
                    for feature in important_features:
                        row[feature] = pred['Input'][feature]
                    
                    history_table.append(row)
                
                # Convert to dataframe and display
                history_df = pd.DataFrame(history_table)
                st.dataframe(history_df)
                
                # Option to clear history
                if st.button("Clear History"):
                    st.session_state['prediction_history'] = []
                    st.experimental_rerun()
            
            # Add a feature to compare different scenarios
            st.subheader("Compare Different Scenarios")
            if st.checkbox("Enable Scenario Comparison"):
                # Create scenarios
                scenario_1 = input_data.copy()
                scenario_2 = input_data.copy()
                
                # Select features to modify
                modified_feature = st.selectbox("Select feature to modify", selected_features)
                
                # Create two columns for the scenarios
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Scenario 1")
                    # Check the data type of the selected feature
                    if st.session_state['data'][modified_feature].dtype in ['int64', 'float64']:
                        # For numerical features
                        min_val = float(st.session_state['data'][modified_feature].min())
                        max_val = float(st.session_state['data'][modified_feature].max())
                        
                        # Use number input for numerical features
                        if st.session_state['data'][modified_feature].dtype == 'int64':
                            scenario_1[modified_feature] = st.number_input(
                                f"{modified_feature.capitalize()} (Scenario 1)", 
                                min_value=int(min_val), 
                                max_value=int(max_val), 
                                value=int(scenario_1[modified_feature]),
                                step=1,
                                key="scenario1"
                            )
                        else:
                            scenario_1[modified_feature] = st.number_input(
                                f"{modified_feature.capitalize()} (Scenario 1)", 
                                min_value=min_val, 
                                max_value=max_val, 
                                value=scenario_1[modified_feature],
                                format="%.2f",
                                key="scenario1"
                            )
                    else:
                        # For categorical features
                        options = st.session_state['data'][modified_feature].unique().tolist()
                        scenario_1[modified_feature] = st.selectbox(
                            f"{modified_feature.capitalize()} (Scenario 1)", 
                            options,
                            index=options.index(scenario_1[modified_feature]) if scenario_1[modified_feature] in options else 0,
                            key="scenario1"
                        )
                
                with col2:
                    st.subheader("Scenario 2")
                    # Check the data type of the selected feature
                    if st.session_state['data'][modified_feature].dtype in ['int64', 'float64']:
                        # For numerical features
                        min_val = float(st.session_state['data'][modified_feature].min())
                        max_val = float(st.session_state['data'][modified_feature].max())
                        
                        # Use number input for numerical features
                        if st.session_state['data'][modified_feature].dtype == 'int64':
                            scenario_2[modified_feature] = st.number_input(
                                f"{modified_feature.capitalize()} (Scenario 2)", 
                                min_value=int(min_val), 
                                max_value=int(max_val), 
                                value=int(scenario_2[modified_feature]),
                                step=1,
                                key="scenario2"
                            )
                        else:
                            scenario_2[modified_feature] = st.number_input(
                                f"{modified_feature.capitalize()} (Scenario 2)", 
                                min_value=min_val, 
                                max_value=max_val, 
                                value=scenario_2[modified_feature],
                                format="%.2f",
                                key="scenario2"
                            )
                    else:
                        # For categorical features
                        options = st.session_state['data'][modified_feature].unique().tolist()
                        scenario_2[modified_feature] = st.selectbox(
                            f"{modified_feature.capitalize()} (Scenario 2)", 
                            options,
                            index=options.index(scenario_2[modified_feature]) if scenario_2[modified_feature] in options else 0,
                            key="scenario2"
                        )
                
                # Compare button
                if st.button("Compare Scenarios"):
                    # Create dataframes from scenarios
                    scenario_1_df = pd.DataFrame([scenario_1])
                    scenario_2_df = pd.DataFrame([scenario_2])
                    
                    # Make predictions
                    pred_1 = model.predict(scenario_1_df)[0]
                    pred_2 = model.predict(scenario_2_df)[0]
                    
                    # Display predictions
                    st.subheader("Comparison Results")
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Scenario 1 Price", f"${pred_1:,.2f}")
                    
                    with col2:
                        st.metric("Scenario 2 Price", f"${pred_2:,.2f}")
                    
                    with col3:
                        diff = pred_2 - pred_1
                        st.metric("Difference", f"${diff:,.2f}", delta=f"{diff/pred_1*100:.1f}%")
                    
                    # Visualization of the comparison
                    st.subheader("Visual Comparison")
                    comparison_data = pd.DataFrame({
                        'Scenario': ['Scenario 1', 'Scenario 2'],
                        'Predicted Price': [pred_1, pred_2]
                    })
                    
                    fig, ax = plt.subplots(figsize=(10, 5))
                    sns.barplot(x='Scenario', y='Predicted Price', data=comparison_data, ax=ax)
                    plt.title('Price Comparison Between Scenarios')
                    plt.ylabel('Predicted Price ($)')
                    st.pyplot(fig)