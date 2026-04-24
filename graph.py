import matplotlib.pyplot as plt
import numpy as np

models = ["Tiny","Base","Small","Medium","Large","Turbo"]

accuracy = [75,82,88,94,98,97.5]
time = [3.22,5.19,17.01,46.34,118.10,113.05]

x = np.arange(len(models))

fig, ax1 = plt.subplots(figsize=(10,6))

ax1.plot(x, accuracy, 'g-o')
ax1.set_xlabel("Model Size")
ax1.set_ylabel("Accuracy (%)", color='green')
ax1.set_xticks(x)
ax1.set_xticklabels(models)


ax2 = ax1.twinx()
ax2.plot(x, time, 'r-o')
ax2.set_ylabel("Runtime (seconds)", color='red')

plt.title("Scaling Behavior of Whisper Models")
plt.show()