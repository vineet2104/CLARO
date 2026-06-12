Modify the max limit

- Use the 10 max step budget only for grasp tool calls, pushes like perception are free

Modify the system prompt for CLARO:

- Encourage the model to also use grasp_and_remove as a obstacle removal strategy, but mention that we have a max budget of 10 grasps per episode so use wisely as we need sufficient number of grasp tool calls once the object is visible

Reduce grasp confidence in tools.py

- Set it to 0.65 instead of 0.8

