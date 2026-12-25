"""Windows child ownership. A suspended child joins a kill-on-close Job first."""

import os
import subprocess
import threading

import pywintypes
import win32api
import win32con
import win32event
import win32job
import win32process


class OwnedProcess:
    """No PID searches or external service reuse. Job handle is never inherited."""

    def __init__(self, args, *, cwd, log, env=None):
        if os.name != "nt":
            raise RuntimeError("本运行时仅支持 Windows x64")
        self.lock = threading.RLock()
        self.job = None
        self.process = None
        thread = None
        try:
            # pywin32 312 requires a string; empty creates an independent unnamed Job.
            self.job = win32job.CreateJobObject(None, "")
            limits = win32job.QueryInformationJobObject(self.job, win32job.JobObjectExtendedLimitInformation)
            limits["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            win32job.SetInformationJobObject(self.job, win32job.JobObjectExtendedLimitInformation, limits)
            import _winapi
            import msvcrt

            # pywin32 STARTUPINFO does not expose a handle_list. Keep CPython's
            # creation bridge so only the log handle can be inherited by the child.
            startup = subprocess.STARTUPINFO()
            startup.dwFlags = subprocess.STARTF_USESTDHANDLES
            startup.hStdOutput = startup.hStdError = msvcrt.get_osfhandle(log.fileno())
            startup.hStdInput = _winapi.GetStdHandle(_winapi.STD_INPUT_HANDLE)
            inherited = os.get_handle_inheritable(startup.hStdOutput)
            os.set_handle_inheritable(startup.hStdOutput, True)
            startup.lpAttributeList = {"handle_list": [startup.hStdOutput]}
            try:
                self.process, thread, self.pid, _ = _winapi.CreateProcess(
                    str(args[0]), subprocess.list2cmdline([str(a) for a in args]),
                    None, None, True, subprocess.CREATE_NO_WINDOW | win32con.CREATE_SUSPENDED,
                    env, str(cwd), startup,
                )
            finally:
                os.set_handle_inheritable(startup.hStdOutput, inherited)
            win32job.AssignProcessToJobObject(self.job, self.process)
            win32process.ResumeThread(thread)
        except BaseException as error:
            try:
                # Assignment or restoring inheritance can fail before Job ownership.
                if self.process is not None:
                    win32process.TerminateProcess(self.process, 1)
            finally:
                self.close()
            if isinstance(error, pywintypes.error):
                raise OSError(0, error.strerror, None, error.winerror) from None
            raise
        finally:
            if thread is not None:
                win32api.CloseHandle(thread)

    def poll(self):
        with self.lock:
            if self.process is None:
                return 0
            try:
                return (None if win32event.WaitForSingleObject(self.process, 0) == win32event.WAIT_TIMEOUT
                        else win32process.GetExitCodeProcess(self.process))
            except pywintypes.error as error:
                raise OSError(0, error.strerror, None, error.winerror) from None

    def close(self):
        with self.lock:
            termination_error = None
            if self.job is not None:
                try:
                    win32job.TerminateJobObject(self.job, 1)
                except pywintypes.error as error:
                    termination_error = error
                finally:
                    # Kill-on-close remains a fallback if explicit termination fails.
                    self.job.Close()
                    self.job = None
            if self.process is not None:
                try:
                    if win32event.WaitForSingleObject(self.process, 5000) == win32event.WAIT_TIMEOUT:
                        raise RuntimeError("项目翻译子进程未能退出")
                    win32api.CloseHandle(self.process)
                    self.process = None
                except pywintypes.error as error:
                    raise OSError(0, error.strerror, None, error.winerror) from None
            if termination_error is not None:
                raise OSError(0, termination_error.strerror, None, termination_error.winerror) from None
