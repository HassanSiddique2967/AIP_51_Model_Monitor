# -------------------------------------------------------------------
# This code is to check datacapture setup on endpoint and multi-row inference
# -------------------------------------------------------------------

import boto3
import pandas as pd

# -------------------------------------------------------------------
# 1. Setup
# -------------------------------------------------------------------
region = "us-east-1"   # your AWS region
endpoint_name = "xgboost-endpoint"   # update if different

runtime_client = boto3.client("sagemaker-runtime", region_name=region)

# -------------------------------------------------------------------
# 2. Load test data
# -------------------------------------------------------------------
test_df = pd.read_csv("test_prepared.csv", header=None)

X_test = test_df.iloc[:, 1:]   # features only (exclude target)
y_test = test_df.iloc[:, 0]    # ground truth

# -------------------------------------------------------------------
# 3. Loop over rows for inference
# -------------------------------------------------------------------
for i in range(10):  # send first 5 rows (change or remove limit as needed)
    # Convert row to CSV string
    row = X_test.iloc[i].tolist()
    row_csv = ",".join(map(str, row))

    # Print the row being sent
    print(f"\n Input row {i}:", row_csv)

    # Send request to endpoint
    response = runtime_client.invoke_endpoint(
        EndpointName=endpoint_name,
        ContentType="text/csv",
        Body=row_csv
    )

    # Read and process response
    result = response["Body"].read().decode("utf-8").strip()
    pred_prob = float(result)
    pred_class = 1 if pred_prob > 0.5 else 0

    # Print results
    print(f"🔹 Raw prediction: {result}")
    print(f"🔹 Predicted probability: {pred_prob:.4f}")
    print(f"🔹 Predicted class: {pred_class}")
    print(f"🔹 True label: {int(y_test.iloc[i])}")
