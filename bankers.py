import pandas as pd
import numpy as np

# bankers
def is_safe_state(allocation, maximum, available):
    n, m = allocation.shape
    need = maximum - allocation
    work = available.copy()
    finish = [False] * n
    while True:
        progress = False
        for i in range(n):
            if not finish[i] and np.all(need[i] <= work):
                work += allocation[i]
                finish[i] = True
                progress = True
        if not progress:
            break
    return all(finish)

# dataset load
df = pd.read_csv("dataset.csv")

# fix dataset IF MAX < ALLOC
for i in range(1, 6):
    df[f"MaxNeed_R{i}"] = np.maximum(df[f"MaxNeed_R{i}"], df[f"Allocated_R{i}"])

# total resources
Total = np.array([10, 10, 10, 10, 10])

# chech each system state
predicted_results = []
for sys_id in df["System_ID"].unique():
    system_df = df[df["System_ID"] == sys_id]
    allocation = system_df[[f"Allocated_R{i}" for i in range(1,6)]].values
    maximum = system_df[[f"MaxNeed_R{i}" for i in range(1,6)]].values
    available = Total - allocation.sum(axis=0)
    safe = is_safe_state(allocation, maximum, available)
    predicted_results.append(0 if safe else 1)

# compare result
actual_results = df.groupby("System_ID")["deadlock"].first().values
predicted_results = np.array(predicted_results)
accuracy = np.mean(predicted_results == actual_results) * 100

print(" Banker's Algorithm Verification Completed")
print(f"Total system states checked: {len(actual_results)}")
print(f"Accuracy compared to dataset: {accuracy:.2f}%")

mismatch_indices = np.where(predicted_results != actual_results)[0]
if len(mismatch_indices) > 0:
    print(f"\n⚠ Mismatched states ({len(mismatch_indices)}): {mismatch_indices + 1}")
else:
    print("\n All results match perfectly!")

# Save 
report = pd.DataFrame({
    "System_ID": df["System_ID"].unique(),
    "Actual_deadlock": actual_results,
    "Predicted_deadlock": predicted_results
})
report.to_csv("bankers_verification_report.csv", index=False)
print("\n Saved verification report as 'bankers_verification_report.csv'")
