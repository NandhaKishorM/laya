namespace Laya;

/// <summary>
/// Where a <see cref="LayaRouter"/> loads a checkpoint it was told about from (<see cref="LayaRouter.Register(string, CheckpointSource?, string?)"/>,
/// <see cref="LayaRouterOptions.Models"/>). The three forms Python's <c>Router.register</c> accepts: a Hub repository id, a
/// <c>(repo, subfolder)</c> pair, and a local directory holding the exported checkpoint (the same string form as a repository id:
/// an existing directory, or a path that starts with <c>/</c>, <c>./</c>, <c>../</c> or is rooted, is read as a local path).
/// </summary>
/// <remarks>
/// A source made with <see cref="Of(string)"/> and one made with <see cref="Of(string, string?)"/> differ even when they name
/// the same place, as a Python string and a tuple do: registering a name again with the other form replaces it and unloads the
/// resident checkpoint. Revision pins stay per router (<see cref="LayaRouterOptions.Revision"/>,
/// <see cref="LayaRouterOptions.Revisions"/>).
/// </remarks>
public sealed record CheckpointSource
{
    private CheckpointSource(string repo, string? subfolder, bool isPair)
    {
        Repo = repo;
        Subfolder = subfolder;
        IsPair = isPair;
    }

    /// <summary>The Hub repository id, or the local directory.</summary>
    public string Repo { get; }

    /// <summary>The folder inside <see cref="Repo"/> that holds the checkpoint, or <see langword="null"/> for its root.</summary>
    public string? Subfolder { get; }

    /// <summary>Whether this is the <c>(repo, subfolder)</c> form rather than a bare repository id or path.</summary>
    public bool IsPair { get; }

    /// <summary>A Hub repository id or a local directory (Python's string source).</summary>
    public static CheckpointSource Of(string repoOrPath)
    {
        ArgumentNullException.ThrowIfNull(repoOrPath);
        return new CheckpointSource(repoOrPath, null, false);
    }

    /// <summary>A <c>(repo, subfolder)</c> pair (Python's tuple source); a <see langword="null"/> or empty subfolder means the root.</summary>
    public static CheckpointSource Of(string repoOrPath, string? subfolder)
    {
        ArgumentNullException.ThrowIfNull(repoOrPath);
        return new CheckpointSource(repoOrPath, subfolder, true);
    }

    /// <summary>A local directory holding <c>model.onnx</c> (or <c>encoder.onnx</c> and <c>head.onnx</c>) and its config and tokenizer.</summary>
    public static CheckpointSource Directory(string path) => Of(path);

    /// <summary>A bare string is a repository id or a path.</summary>
    public static implicit operator CheckpointSource(string repoOrPath) => Of(repoOrPath);

    /// <summary>Python's <c>_repo_str</c>: <c>repo</c>, or <c>repo/subfolder</c> when there is a subfolder.</summary>
    public override string ToString() => string.IsNullOrEmpty(Subfolder) ? Repo : Repo + "/" + Subfolder;

    // The same string with a leading ~ expanded, as Python's os.path.expanduser does for a string source (router.py:1082).
    internal CheckpointSource ExpandUser() =>
        IsPair || !Repo.StartsWith('~') ? this : new CheckpointSource(ExpandUser(Repo), null, false);

    // os.path.expanduser: USERPROFILE (else HOMEDRIVE + HOMEPATH) on Windows, HOME (else the account's home) elsewhere.
    private static string ExpandUser(string path)
    {
        string? home;
        if (OperatingSystem.IsWindows())
        {
            home = Environment.GetEnvironmentVariable("USERPROFILE");
            if (string.IsNullOrEmpty(home))
            {
                var dir = Environment.GetEnvironmentVariable("HOMEPATH");
                if (string.IsNullOrEmpty(dir)) return path;
                home = (Environment.GetEnvironmentVariable("HOMEDRIVE") ?? "") + dir;
            }
        }
        else
        {
            home = Environment.GetEnvironmentVariable("HOME");
            if (string.IsNullOrEmpty(home)) home = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            if (string.IsNullOrEmpty(home)) return path;
            home = home.TrimEnd('/');
        }
        var end = 1;
        while (end < path.Length && path[end] != '/' && (!OperatingSystem.IsWindows() || path[end] != '\\')) end++;
        if (end != 1)
        {
            // ~user: Python (ntpath) reads it as a sibling of the home directory; POSIX needs the password database.
            if (!OperatingSystem.IsWindows()) return path;
            var user = path[1..end];
            if (!string.Equals(user, Environment.GetEnvironmentVariable("USERNAME"), StringComparison.Ordinal))
                home = Path.Combine(Path.GetDirectoryName(home.TrimEnd('\\', '/')) ?? "", user);
        }
        return home + path[end..];
    }
}

/// <summary>
/// One entry of <see cref="LayaRouter.Registered"/>: a checkpoint registered beside the three built-in ones (Python's
/// <c>Router.registered</c> value <c>{"source": ..., "description": ...}</c>).
/// </summary>
/// <param name="Name">The canonical lowercase name.</param>
/// <param name="Source">
/// The source as Python prints it (<c>repo</c> or <c>repo/subfolder</c>), or <see langword="null"/> for a name that was attached
/// with no source (<see cref="LayaRouter.Attach"/>).
/// </param>
/// <param name="Description">The free text given to <see cref="LayaRouter.Register(string, CheckpointSource?, string?)"/>, or <see langword="null"/>.</param>
public sealed record RegisteredCheckpoint(string Name, string? Source, string? Description);
