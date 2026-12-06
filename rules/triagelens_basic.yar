/*
 * TriageLens Starter Heuristic YARA Rules
 * ---------------------------------------
 * Generic, defensive static-triage rules written from scratch for educational
 * and first-pass triage use. Matches are indicators for analyst review, never
 * standalone proof of malicious intent.
 */

rule TriageLens_UPX_Section_Names
{
    meta:
        description = "PE contains UPX packer section name markers (UPX0/UPX1/UPX2)"
        severity = "medium"
        author = "TriageLens"
        category = "packer"

    strings:
        $mz = "MZ"
        $upx0 = "UPX0" ascii
        $upx1 = "UPX1" ascii
        $upx2 = "UPX2" ascii
        $upx_sig = "UPX!" ascii

    condition:
        $mz at 0 and (($upx0 and $upx1) or $upx2 or $upx_sig)
}

rule TriageLens_Common_Packer_Sections
{
    meta:
        description = "PE contains section names associated with common commercial or open packers"
        severity = "medium"
        author = "TriageLens"
        category = "packer"

    strings:
        $mz = "MZ"
        $s1 = ".aspack" ascii nocase
        $s2 = ".mpress" ascii nocase
        $s3 = ".petite" ascii nocase
        $s4 = ".themida" ascii nocase
        $s5 = ".vmp0" ascii nocase
        $s6 = ".enigma" ascii nocase

    condition:
        $mz at 0 and any of ($s*)
}

rule TriageLens_Process_Injection_API_Cluster
{
    meta:
        description = "PE references classic remote process-injection API triplet (VirtualAllocEx + WriteProcessMemory + remote thread API)"
        severity = "high"
        author = "TriageLens"
        category = "suspicious_api"

    strings:
        $mz = "MZ"
        $alloc = "VirtualAllocEx" ascii
        $write = "WriteProcessMemory" ascii
        $thread1 = "CreateRemoteThread" ascii
        $thread2 = "NtCreateThreadEx" ascii
        $thread3 = "QueueUserAPC" ascii

    condition:
        $mz at 0 and $alloc and $write and any of ($thread*)
}

rule TriageLens_AntiDebug_And_Dynamic_Loader
{
    meta:
        description = "PE combines anti-debugging API strings with dynamic API resolution markers"
        severity = "medium"
        author = "TriageLens"
        category = "evasion_indicator"

    strings:
        $mz = "MZ"
        $dbg1 = "IsDebuggerPresent" ascii
        $dbg2 = "CheckRemoteDebuggerPresent" ascii
        $dbg3 = "NtQueryInformationProcess" ascii
        $dyn1 = "GetProcAddress" ascii
        $dyn2 = "LoadLibraryA" ascii
        $dyn3 = "LoadLibraryW" ascii

    condition:
        $mz at 0 and 2 of ($dbg*) and $dyn1 and ($dyn2 or $dyn3)
}

rule TriageLens_Embedded_PE_Stub_Indicator
{
    meta:
        description = "PE contains a second 'This program cannot be run in DOS mode' stub, indicating a possible embedded PE"
        severity = "medium"
        author = "TriageLens"
        category = "dropper_indicator"

    strings:
        $mz = "MZ"
        $dos_stub = "This program cannot be run in DOS mode" ascii

    condition:
        $mz at 0 and #dos_stub >= 2
}

rule TriageLens_Downloader_API_And_URL
{
    meta:
        description = "PE references URL download APIs alongside embedded HTTP/HTTPS URL strings"
        severity = "low"
        author = "TriageLens"
        category = "network_indicator"

    strings:
        $mz = "MZ"
        $dl1 = "URLDownloadToFile" ascii nocase
        $dl2 = "InternetOpenUrl" ascii nocase
        $dl3 = "WinHttpOpen" ascii nocase
        $http = "http://" ascii nocase
        $https = "https://" ascii nocase

    condition:
        $mz at 0 and any of ($dl*) and ($http or $https)
}
