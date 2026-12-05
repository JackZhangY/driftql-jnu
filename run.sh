#!/bin/bash


pids=()
for ((i=0;i<5;i+=1)); do
    python main.py --env_name=antmaze-medium-play-v2 --agent.drift_temp=0.5 --agent.alpha=5 --agent.kernel=gaussian
    pids+=($!)
done

for pid in "${pids[@]}"; do
    wait $pid
done