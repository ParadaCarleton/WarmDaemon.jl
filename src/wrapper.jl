# DaemonMode runs this file for every warmd request, in a fresh module whose ARGS hold the request (`parse_request`).
exit(Main.WarmDaemon.run_request(@__MODULE__, ARGS))
