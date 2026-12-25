use anyhow::{anyhow, Context, Result};
use std::path::{Path, PathBuf};
use std::process::Command;

pub const SYSTEMD_UNIT_NAME: &str = "gpu-swarm.service";
pub const LAUNCHD_LABEL: &str = "dev.gpuswarm.node";
pub const WINDOWS_RUN_VALUE: &str = "GPU-Swarm";
pub const WINDOWS_RUN_KEY: &str = r"HKCU\Software\Microsoft\Windows\CurrentVersion\Run";

fn validate_exe_and_args(exe: &Path, args: &[String]) -> Result<String> {
    if exe.as_os_str().is_empty() {
        return Err(anyhow!("Executable path must not be empty"));
    }
    let exe_str = exe
        .to_str()
        .ok_or_else(|| anyhow!("Executable path is not valid UTF-8"))?;
    if exe_str.chars().any(|c| c.is_control()) {
        return Err(anyhow!("Executable path must not contain control characters"));
    }
    for arg in args {
        if arg.chars().any(|c| c.is_control()) {
            return Err(anyhow!("Service argument must not contain control characters"));
        }
    }
    Ok(exe_str.to_string())
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

fn systemd_quote(s: &str) -> String {
    if s.is_empty()
        || s.chars()
            .any(|c| c.is_whitespace() || matches!(c, '"' | '\\' | '\'' | '%'))
    {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for ch in s.chars() {
            match ch {
                '\\' => out.push_str("\\\\"),
                '"' => out.push_str("\\\""),
                '%' => out.push_str("%%"),
                _ => out.push(ch),
            }
        }
        out.push('"');
        out
    } else {
        s.to_string()
    }
}

fn home_dir() -> Result<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .ok_or_else(|| anyhow!("Could not determine home directory (HOME/USERPROFILE not set)"))
}

#[cfg(target_os = "linux")]
fn systemd_unit_path() -> Result<PathBuf> {
    Ok(home_dir()?
        .join(".config")
        .join("systemd")
        .join("user")
        .join(SYSTEMD_UNIT_NAME))
}

#[cfg(target_os = "macos")]
fn launchd_plist_path() -> Result<PathBuf> {
    Ok(home_dir()?
        .join("Library")
        .join("LaunchAgents")
        .join(format!("{LAUNCHD_LABEL}.plist")))
}

/// Renders a `systemd --user` unit file for running the GPU-Swarm node in the background.
pub fn render_systemd_unit(exe: &Path, args: &[String]) -> String {
    let mut exec_parts = Vec::with_capacity(1 + args.len());
    exec_parts.push(systemd_quote(&exe.to_string_lossy()));
    for arg in args {
        exec_parts.push(systemd_quote(arg));
    }
    let exec_start = exec_parts.join(" ");

    format!(
        "[Unit]\n\
Description=GPU-Swarm P2P Node\n\
After=network-online.target\n\
Wants=network-online.target\n\
\n\
[Service]\n\
Type=simple\n\
ExecStart={exec_start}\n\
Restart=on-failure\n\
RestartSec=5\n\
\n\
[Install]\n\
WantedBy=default.target\n"
    )
}

/// Renders a macOS `launchd` property list (`.plist`) for running the GPU-Swarm node on login.
pub fn render_launchd_plist(exe: &Path, args: &[String]) -> String {
    let log_path = std::env::var_os("HOME")
        .map(|h| {
            PathBuf::from(h)
                .join("Library")
                .join("Logs")
                .join("gpu-swarm.log")
                .to_string_lossy()
                .to_string()
        })
        .unwrap_or_else(|| "~/Library/Logs/gpu-swarm.log".to_string());

    let mut prog_args = String::new();
    prog_args.push_str(&format!(
        "        <string>{}</string>\n",
        xml_escape(&exe.to_string_lossy())
    ));
    for arg in args {
        prog_args.push_str(&format!("        <string>{}</string>\n", xml_escape(arg)));
    }
    let escaped_log = xml_escape(&log_path);

    format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n<plist version=\"1.0\">\n<dict>\n    <key>Label</key>\n    <string>{LAUNCHD_LABEL}</string>\n    <key>ProgramArguments</key>\n    <array>\n{prog_args}    </array>\n    <key>RunAtLoad</key>\n    <true/>\n    <key>KeepAlive</key>\n    <true/>\n    <key>StandardOutPath</key>\n    <string>{escaped_log}</string>\n    <key>StandardErrorPath</key>\n    <string>{escaped_log}</string>\n</dict>\n</plist>\n"
    )
}

/// Installs the GPU-Swarm background auto-start service for the current OS user.
pub fn install_background_service(exe: &Path, args: &[String]) -> Result<String> {
    let exe_str = validate_exe_and_args(exe, args)?;

    #[cfg(target_os = "linux")]
    {
        let unit_path = systemd_unit_path()?;
        if let Some(parent) = unit_path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create {}", parent.display()))?;
        }
        let unit_content = render_systemd_unit(Path::new(&exe_str), args);
        std::fs::write(&unit_path, unit_content)
            .with_context(|| format!("Failed to write {}", unit_path.display()))?;

        let reload_ok = Command::new("systemctl")
            .args(["--user", "daemon-reload"])
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        let enable_ok = reload_ok
            && Command::new("systemctl")
                .args(["--user", "enable", "--now", SYSTEMD_UNIT_NAME])
                .status()
                .map(|s| s.success())
                .unwrap_or(false);

        if enable_ok {
            Ok(format!(
                "Installed and started systemd user service at {}",
                unit_path.display()
            ))
        } else {
            Ok(format!(
                "Wrote systemd user service at {} (run `systemctl --user daemon-reload && systemctl --user enable --now {SYSTEMD_UNIT_NAME}` to activate)",
                unit_path.display()
            ))
        }
    }

    #[cfg(target_os = "macos")]
    {
        let plist_path = launchd_plist_path()?;
        if let Some(parent) = plist_path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("Failed to create {}", parent.display()))?;
        }
        let logs_dir = home_dir()?.join("Library").join("Logs");
        let _ = std::fs::create_dir_all(&logs_dir);

        let plist_content = render_launchd_plist(Path::new(&exe_str), args);
        std::fs::write(&plist_path, plist_content)
            .with_context(|| format!("Failed to write {}", plist_path.display()))?;

        let loaded = Command::new("launchctl")
            .args(["load", "-w"])
            .arg(&plist_path)
            .status()
            .map(|s| s.success())
            .unwrap_or(false);

        if loaded {
            Ok(format!(
                "Installed and loaded launchd agent at {}",
                plist_path.display()
            ))
        } else {
            Ok(format!(
                "Wrote launchd agent at {} (run `launchctl load -w {}` to activate)",
                plist_path.display(),
                plist_path.display()
            ))
        }
    }

    #[cfg(target_os = "windows")]
    {
        let mut cmdline = format!("\"{}\"", exe_str.replace('"', "\\\""));
        for arg in args {
            if arg.chars().any(|c| c.is_whitespace() || c == '"') {
                cmdline.push_str(&format!(" \"{}\"", arg.replace('"', "\\\"")));
            } else {
                cmdline.push(' ');
                cmdline.push_str(arg);
            }
        }
        let status = Command::new("reg.exe")
            .args([
                "add",
                WINDOWS_RUN_KEY,
                "/v",
                WINDOWS_RUN_VALUE,
                "/t",
                "REG_SZ",
                "/d",
                &cmdline,
                "/f",
            ])
            .status()
            .context("Failed to execute reg.exe")?;
        if !status.success() {
            return Err(anyhow!("reg.exe failed with status {status}"));
        }
        Ok(format!(
            "Installed Windows Run entry {WINDOWS_RUN_KEY}\\{WINDOWS_RUN_VALUE}"
        ))
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        let _ = exe_str;
        Err(anyhow!("Background service installation is not supported on this OS"))
    }
}

/// Uninstalls the GPU-Swarm background auto-start service for the current OS user.
pub fn uninstall_background_service() -> Result<String> {
    #[cfg(target_os = "linux")]
    {
        let _ = Command::new("systemctl")
            .args(["--user", "disable", "--now", SYSTEMD_UNIT_NAME])
            .status();
        let unit_path = systemd_unit_path()?;
        if unit_path.exists() {
            std::fs::remove_file(&unit_path)
                .with_context(|| format!("Failed to remove {}", unit_path.display()))?;
        }
        let _ = Command::new("systemctl")
            .args(["--user", "daemon-reload"])
            .status();
        Ok(format!(
            "Uninstalled systemd user service ({})",
            unit_path.display()
        ))
    }

    #[cfg(target_os = "macos")]
    {
        let plist_path = launchd_plist_path()?;
        let _ = Command::new("launchctl")
            .args(["unload", "-w"])
            .arg(&plist_path)
            .status();
        if plist_path.exists() {
            std::fs::remove_file(&plist_path)
                .with_context(|| format!("Failed to remove {}", plist_path.display()))?;
        }
        Ok(format!("Uninstalled launchd agent ({})", plist_path.display()))
    }

    #[cfg(target_os = "windows")]
    {
        let status = Command::new("reg.exe")
            .args(["delete", WINDOWS_RUN_KEY, "/v", WINDOWS_RUN_VALUE, "/f"])
            .status()
            .context("Failed to execute reg.exe")?;
        if status.success() {
            Ok(format!(
                "Removed Windows Run entry {WINDOWS_RUN_KEY}\\{WINDOWS_RUN_VALUE}"
            ))
        } else {
            Ok("Windows Run entry was not present".to_string())
        }
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        Err(anyhow!("Background service uninstallation is not supported on this OS"))
    }
}

/// Returns `true` if the background auto-start service appears to be installed.
pub fn is_background_service_installed() -> bool {
    #[cfg(target_os = "linux")]
    {
        systemd_unit_path().map(|p| p.exists()).unwrap_or(false)
    }

    #[cfg(target_os = "macos")]
    {
        launchd_plist_path().map(|p| p.exists()).unwrap_or(false)
    }

    #[cfg(target_os = "windows")]
    {
        Command::new("reg.exe")
            .args(["query", WINDOWS_RUN_KEY, "/v", WINDOWS_RUN_VALUE])
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_valid_systemd_unit() {
        let exe = Path::new("/opt/gpu swarm/swarm-cli");
        let args = vec![
            "--auto-layers".to_string(),
            "--name".to_string(),
            "my node".to_string(),
            "--total".to_string(),
            "24".to_string(),
        ];
        let unit = render_systemd_unit(exe, &args);
        assert!(unit.contains("[Unit]"));
        assert!(unit.contains("[Service]"));
        assert!(unit.contains("[Install]"));
        assert!(unit.contains("ExecStart=\"/opt/gpu swarm/swarm-cli\" --auto-layers --name \"my node\" --total 24"));
        assert!(unit.contains("Restart=on-failure"));
        assert!(unit.contains("WantedBy=default.target"));
    }

    #[test]
    fn renders_xml_escaped_launchd_plist() {
        let exe = Path::new("/Applications/GPU&Swarm/swarm-cli");
        let args = vec![
            "--name".to_string(),
            "node<1>&\"test\"".to_string(),
            "--auto-layers".to_string(),
        ];
        let plist = render_launchd_plist(exe, &args);
        assert!(plist.contains("<key>Label</key>"));
        assert!(plist.contains("<string>dev.gpuswarm.node</string>"));
        assert!(plist.contains("<key>RunAtLoad</key>\n    <true/>"));
        assert!(plist.contains("<key>KeepAlive</key>\n    <true/>"));
        assert!(plist.contains("gpu-swarm.log"));
        assert!(plist.contains("/Applications/GPU&amp;Swarm/swarm-cli"));
        assert!(plist.contains("node&lt;1&gt;&amp;&quot;test&quot;"));
        assert!(!plist.contains("node<1>"));
    }

    #[test]
    fn rejects_empty_exe_and_control_chars() {
        assert!(validate_exe_and_args(Path::new(""), &[]).is_err());
        assert!(validate_exe_and_args(Path::new("/usr/bin/bad\nexe"), &[]).is_err());
        assert!(validate_exe_and_args(
            Path::new("/usr/bin/swarm-cli"),
            &["--name".to_string(), "bad\x00value".to_string()]
        )
        .is_err());
        assert!(validate_exe_and_args(
            Path::new("/usr/bin/swarm-cli"),
            &["--name".to_string(), "ok-node".to_string()]
        )
        .is_ok());
    }
}
