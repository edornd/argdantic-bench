"""The `lab` CLI built with argdantic, on the shared backend."""

from argdantic import App

lab = App("lab", description="Train models, prepare data and manage runs.")
train = App("train", description="Start training runs and work with their records.")
data = App("data", description="Read and convert raw datasets.")
shards = App("shards", description="Convert raw files into shards.")
admin = App("admin", description="Administrative commands that change or delete records.")
admin_runs = App("runs", description="Delete run records.")

data.add(shards)
admin.add(admin_runs)
lab.add(train)
lab.add(data)
lab.add(admin)


def main() -> None:
    """Entry point of the `lab-argdantic` script."""
    lab()
