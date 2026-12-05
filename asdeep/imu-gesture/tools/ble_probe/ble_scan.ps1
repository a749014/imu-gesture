param([int]$Seconds = 8)

# Passive BLE advertisement scan: list address / local name / RSSI. No pairing needed.
# NOTE: keep this file ASCII-only; Windows PowerShell 5.1 reads .ps1 as ANSI.

$ErrorActionPreference = "Stop"
[Windows.Devices.Bluetooth.Advertisement.BluetoothLEAdvertisementWatcher, Windows.Devices.Bluetooth, ContentType = WindowsRuntime] | Out-Null
[Windows.Devices.Bluetooth.Advertisement.BluetoothLEScanningMode, Windows.Devices.Bluetooth, ContentType = WindowsRuntime] | Out-Null

$watcher = New-Object Windows.Devices.Bluetooth.Advertisement.BluetoothLEAdvertisementWatcher
$watcher.ScanningMode = [Windows.Devices.Bluetooth.Advertisement.BluetoothLEScanningMode]::Active

$script:seen = @{}

$handler = {
    param($sender, $e)
    $key = ("{0:X12}" -f $e.BluetoothAddress)
    $name = $e.Advertisement.LocalName
    $rssi = $e.RawSignalStrengthInDBm
    if (-not $script:seen.ContainsKey($key)) {
        $script:seen[$key] = [pscustomobject]@{ Addr = $key; Name = $name; Rssi = $rssi; Count = 1 }
    } else {
        $item = $script:seen[$key]
        $item.Count++
        if ($name) { $item.Name = $name }
        $item.Rssi = $rssi
    }
}

$watcher.add_Received($handler)
$watcher.Start()
Write-Output ("scanning {0}s ..." -f $Seconds)
Start-Sleep -Seconds $Seconds
$watcher.Stop()
Write-Output ("STATUS {0}" -f $watcher.Status)
Write-Output ("found {0} devices" -f $script:seen.Count)
foreach ($k in ($script:seen.Keys | Sort-Object)) {
    $i = $script:seen[$k]
    Write-Output ("{0}  rssi={1,-5}  n={2,-4} name={3}" -f $i.Addr, $i.Rssi, $i.Count, $i.Name)
}
