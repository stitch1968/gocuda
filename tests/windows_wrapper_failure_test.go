//go:build windows

package tests

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestWindowsHardwareWrapperStopsOnVerificationFailure(t *testing.T) {
	temp := t.TempDir()
	wrapper, err := os.ReadFile(filepath.Join("..", "run_hardware_mode.ps1"))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(temp, "run_hardware_mode.ps1"), wrapper, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(temp, "verify_windows_cuda_native_env.ps1"), []byte("exit 37\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command("powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", `.\run_hardware_mode.ps1`)
	cmd.Dir = temp
	output, err := cmd.CombinedOutput()
	var exitErr *exec.ExitError
	if !errors.As(err, &exitErr) || exitErr.ExitCode() != 37 {
		t.Fatalf("exit error = %v, want verifier exit code 37; output:\n%s", err, output)
	}
	if strings.Contains(string(output), "Windows CUDA runtime wrapper") {
		t.Fatalf("command ran after verification failure:\n%s", output)
	}
	if err := os.Remove(filepath.Join(temp, "verify_windows_cuda_native_env.ps1")); err != nil {
		t.Fatal(err)
	}
	cmd = exec.Command("powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", `.\run_hardware_mode.ps1`)
	cmd.Dir = temp
	output, err = cmd.CombinedOutput()
	if err == nil || !strings.Contains(string(output), "CUDA environment verifier not found") ||
		strings.Contains(string(output), "Windows CUDA runtime wrapper") {
		t.Fatalf("missing verifier must fail before command: error = %v; output:\n%s", err, output)
	}
}
