"""Install `project` and its workspace in a Julia without the daemon's system image."""
function instantiate_project!(project::AbstractString, io::IO)::Nothing
    julia = joinpath(Sys.BINDIR, Base.julia_exename())
    install = "using Pkg; Pkg.instantiate(; allow_autoprecomp = false, workspace = true)"
    run(pipeline(`$julia --startup-file=no --project=$project -e $install`; stdin = devnull, stdout = io, stderr = io))
    return nothing
end
