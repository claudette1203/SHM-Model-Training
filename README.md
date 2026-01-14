# Bit Assessment

<b>Task:</b>
In this assignment you are going to implement a program that can predict the sales price of a machine, given cefiain features of the machine. We provide you with a large CSV rtle (114 MB) with all the historical data.

<b>Setup Instructions:</b>

To set up your environment and install dependencies:

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

<b>Add the dataset:</b>

Add the dataset file. It is expected to be called BIT_AI_assignment_data.csv and to be in the main folder. If the path is different, you can change it in the main.py script.

<b>Running the project</b>

By running the main.py,
```bash
python3 ./main.py
```

The program will:

- clean the dataset
- train a model using XGBoost
- train a model using RandomForest
- train a model using CatBoost
- visualize the results

The model efficiency is measured using RMSE, and all of them are improved by using Optuna

<b>IMPORTANT</b>

<i>For the report, I used 40 trials for each model. They take increasively more time. (The last model took 2 hours and a half). To make it faster, uncomment the commands in the train scripts Also, regarding visualization, as the data is big, a fairly similar result would be obtained only by using a sample of the data. As I used SHAP for visualization, using a sample would significantly decrease the usesd time.</i>

The trained model are saved in the models folder and the plots in the plots folder.