"""Held while an installer launches. `hard_exit` takes it for good, so no installer starts after the exit's last scan."""
const INSTALLER_LAUNCH = ReentrantLock()

"""
Install `project` and its workspace in a Julia without the daemon's system image.
Pass the daemon's current load path, depots and offline setting to the child.
"""
function instantiate_project!(project::AbstractString, io::IO)::Nothing
    julia = joinpath(Sys.BINDIR, Base.julia_exename())
    install = "using Pkg; Pkg.instantiate(; allow_autoprecomp = false, workspace = true)"
    separator = Sys.iswindows() ? ';' : ':'
    command = addenv(`$julia --startup-file=no --project=$project -e $install`,
                     "JULIA_LOAD_PATH" => join(LOAD_PATH, separator), "JULIA_DEPOT_PATH" => join(DEPOT_PATH, separator),
                     "JULIA_PKG_OFFLINE" => string(Pkg.OFFLINE_MODE[]), "JULIA_NUM_THREADS" => string(Threads.nthreads(:default)))
    installer = @lock INSTALLER_LAUNCH run(pipeline(command; stdin = devnull, stdout = io, stderr = io); wait = false)
    wait(installer)
    success(installer) || error("the install of $project failed with exit code $(installer.exitcode)")
    return nothing
end
