# Pro 6000 deployment

Use a GPU host you administer. Install the video generation service and its model dependencies on that host. Keep host access details in your local SSH configuration.

To connect, replace both parts of the following placeholder with your own SSH user and host before running the command.

```text
ssh user@<your-gpu-host>
```

Use loopback binding for a service intended to be reached through a local SSH tunnel. Keep model weights and generated output outside the source repository.
