/* Elmer Studio.app/Contents/MacOS/ElmerStudio: runs Resources/main.py with the Python inside the application.

   Python runs in this process, not in a second program, so that macOS shows the application's own name and icon.
   package.py compiles this file with zig cc. */
#include <Python.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void stop_on(PyStatus status) {
    if (PyStatus_Exception(status))
        Py_ExitStatusException(status);
}

int main(int argc, char **argv) {
    char raw[PATH_MAX], exe[PATH_MAX], home[PATH_MAX], script[PATH_MAX];
    uint32_t size = sizeof raw;
    if (_NSGetExecutablePath(raw, &size) != 0 || !realpath(raw, exe)) {
        fprintf(stderr, "ElmerStudio: cannot find its own path\n");
        return 1;
    }
    char contents[PATH_MAX];
    strcpy(contents, exe);
    for (int i = 0; i < 2; i++) {                         /* .../Contents/MacOS/ElmerStudio -> .../Contents */
        char *slash = strrchr(contents, '/');
        if (slash)
            *slash = 0;
    }
    if (snprintf(home, sizeof home, "%s/Resources/python", contents) >= (int)sizeof home ||
        snprintf(script, sizeof script, "%s/Resources/main.py", contents) >= (int)sizeof script) {
        fprintf(stderr, "ElmerStudio: the path of the application is too long\n");
        return 1;
    }

    /* isolated: no PYTHON* variables, no user site-packages, nothing from the current folder */
    PyPreConfig pre;
    PyPreConfig_InitIsolatedConfig(&pre);
    pre.utf8_mode = 1;                                    /* an application started from the Finder has no locale */
    stop_on(Py_PreInitialize(&pre));

    PyConfig config;
    PyConfig_InitIsolatedConfig(&config);
    config.write_bytecode = 0;                            /* a new file in the application would break its signature */
    config.install_signal_handlers = 1;
    stop_on(PyConfig_SetBytesString(&config, &config.home, home));
    stop_on(PyConfig_SetBytesString(&config, &config.program_name, exe));
    stop_on(PyConfig_SetBytesString(&config, &config.executable, exe));
    stop_on(PyConfig_SetBytesString(&config, &config.run_filename, script));
    stop_on(PyConfig_SetBytesArgv(&config, argc, argv));
    stop_on(Py_InitializeFromConfig(&config));
    PyConfig_Clear(&config);
    return Py_RunMain();
}
