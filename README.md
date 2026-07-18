## **Project: Bike Rentals Demand Prediction Using Machine Learning**

### **Project Purpose**
Bike rental providers need accurate demand forecasts to support efficient resource allocation and operational planning. To address this need, this project will develop and evaluate a machine learning regression model using historical data from the Seoul Bike Rental dataset in Python to predict bike rental demand. The completed model will provide accurate demand predictions that can improve planning, optimize bike availability, and support data-driven decision-making for bike rental operations.

### **SMART Goals**
The specific goal is to develop a regression model in Python using the Seoul Bike Rental dataset to predict daily bike rental demand based on historical rental and weather-related variables.  

For the measurable aspect, the model will be evaluated using Mean Absolute Error (MAE), Mean Squared Error (MSE), and the R-Squared (R²) score, with a target R² value of at least 0.90, indicating strong predictive performance.
The achievable component involves using the available historical bike rental dataset, Python development tools, and the required computing resources. Given my experience with Python and introductory machine learning techniques, this project can realistically be completed within two weeks.  

The time-bound component includes beginning the project on July 13, 2026, completing data collection by July 13, 2026, model development by July 20, 2026, and final testing and validation by July 31, 2026.

### **Dataset**

**Dataset:** Seoul Bike Sharing Demand   
**Format:** CSV  
**Size:** 8760 instances   
**Features:** Date, Rented Bike Count, Hour, Temperature, Humidity, Wind Speed, Visibility, Dew Point Temperature, Solar Radiation, Rainfall, Snowfall, Seasons, Holiday, Functioning Day

### **Analytical Method**

**Regression:** Decision Tree Regression, Random Forest Regressor. The model uses a regression approach to predict bike demands. It uses GridSearchCV to identify best parameters, and uses hyperparameter tuning to identify the model and the parameters with the highest predictive performance.

### **Technical Requirements**

**Software:** Python, Google Colab, VS Code  
**Hardware:** Windows 11 Enterprise, 11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz, RAM 16.0 GB, 64-bit operating system, x64-based processor

### **Functional and Nonfunctional Requirements**

**Functional Requirements**  
- The model should predict the number of bike rentals based on historical weather, date, and environmental features.
- The model should accept the selected input features from the Seoul Bike Rental dataset and produce a predicted bike rental count as output.
- The model should preprocess the input data by applying the same transformations used during model training.
- The model should use the optimized regression model developed during the training phase to generate predictions.
- The model should support predictions for previously unseen data.
- The model should evaluate prediction performance using Mean Absolute Error (MAE), Mean Squared Error (MSE), and R-Squared (R²).
- The model should allow comparison of predicted and actual bike rental counts during model evaluation.

**Nonfunctional Requirements**  
- The model should achieve an R-Squared (R²) score of 0.90 or higher on the testing dataset.
- The model should generate predictions in less than 5 seconds.
- The model should prevent data leakage by ensuring that the training and testing datasets remain separate throughout preprocessing, training, and evaluation.
- The model should produce consistent predictions when executed with the same trained model and input data.
- The model should be implemented in Python using the scikit-learn machine learning library.
- The model should validate its performance using previously unseen test data.
- The model should be maintainable, allowing retraining with updated bike rental data without requiring major modifications to the implementation.


### **How to run**

1. Create a virtual environment:
   ```bash
   python -m venv venv
   ```

2. Activate the virtual environment:

   **Windows**
   ```bash
   venv\Scripts\activate
   ```

   **macOS/Linux**
   ```bash
   source venv/bin/activate
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Run the program:
   ```bash
   python main.py
   ```
