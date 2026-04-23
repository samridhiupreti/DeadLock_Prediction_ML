import pandas as pd
import numpy as np

# configuration
num_system_states = 250
num_processes = 5
num_resources = 5
total_resources = np.array([10, 10, 10, 10, 10])

# bankers algo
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

# data generation
rows = []
for sys_id in range(1, num_system_states + 1):
    max_need = np.random.randint(3, 10, size=(num_processes, num_resources))
    allocation = np.random.randint(0, max_need + 1)
    
    # Alternate safe/unsafe setups
    if sys_id % 2 == 0:
        available = total_resources - np.minimum(allocation.sum(axis=0), total_resources // 2)
    else:
        available = total_resources - np.maximum(allocation.sum(axis=0) + np.random.randint(0, 3, size=num_resources), total_resources)
    available = np.clip(available, 0, None)
    
    deadlock = 0 if is_safe_state(allocation, max_need, available) else 1

    for p in range(num_processes):
        row = {
            "System_ID": sys_id,
            "Process": f"P{p+1}",
            **{f"Allocated_R{i+1}": allocation[p, i] for i in range(num_resources)},
            **{f"Request_R{i+1}": max_need[p, i] - allocation[p, i] for i in range(num_resources)},
            **{f"MaxNeed_R{i+1}": max_need[p, i] for i in range(num_resources)},
            **{f"Available_R{i+1}": available[i] for i in range(num_resources)},
            "deadlock": deadlock
        }
        rows.append(row)

# save
df = pd.DataFrame(rows)
df.to_csv("dataset.csv", index=False)

print("Dataset generated successfully: dataset.csv")
print("\nDeadlock distribution (0=Safe, 1=Deadlock):")
print(df['deadlock'].value_counts())
print("\nPreview:")
print(df.head(10))
