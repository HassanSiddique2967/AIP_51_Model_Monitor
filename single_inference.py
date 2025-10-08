import boto3
import pandas as pd

region = "us-east-1"  # replace with your AWS region

# Load test data
test_df = pd.read_csv("test_prepared.csv", header=None)
X_test = test_df.iloc[:, 1:]   # drop target column
y_test = test_df.iloc[:, 0]    # ground truth

# Convert a single row to CSV string
sample_row = ",".join(map(str, X_test.iloc[0].tolist()))

print(sample_row)

# Send request to SageMaker endpoint
runtime_client = boto3.client("sagemaker-runtime", region_name=region)
response = runtime_client.invoke_endpoint(
    EndpointName="xgboost-endpoint",
    ContentType="text/csv",
    Body=sample_row
)

# Response body
result = response["Body"].read().decode("utf-8")
print("Raw prediction:", result)

# Convert to float and threshold if needed
pred_prob = float(result.strip())
pred_class = 1 if pred_prob > 0.5 else 0

print("Predicted probability:", pred_prob)
print("Predicted class:", pred_class)