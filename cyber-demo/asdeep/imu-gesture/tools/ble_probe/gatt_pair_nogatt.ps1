param(
    [string]$Address = "DD:D0:2D:67:CD:14"
)

# Pair without opening a GATT session first (BluetoothLEDevice.FromBluetoothAddressAsync
# opens a connection, which makes PairAsync fail with AccessDenied on some stacks).

$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Runtime.WindowsRuntime | Out-Null

$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]

function Await($op, [Type]$resultType) {
    $m = $asTaskGeneric.MakeGenericMethod($resultType)
    $t = $m.Invoke($null, @($op))
    $t.Wait(-1) | Out-Null
    $t.Result
}

[Windows.Devices.Bluetooth.BluetoothLEDevice, Windows.Devices.Bluetooth, ContentType = WindowsRuntime] | Out-Null
[Windows.Devices.Enumeration.DeviceInformation, Windows.Devices.Enumeration, ContentType = WindowsRuntime] | Out-Null
[Windows.Devices.Enumeration.DeviceInformationCollection, Windows.Devices.Enumeration, ContentType = WindowsRuntime] | Out-Null
[Windows.Devices.Enumeration.DevicePairingResult, Windows.Devices.Enumeration, ContentType = WindowsRuntime] | Out-Null
[Windows.Devices.Enumeration.DeviceUnpairingResult, Windows.Devices.Enumeration, ContentType = WindowsRuntime] | Out-Null

$hex = ($Address -replace ':', '')
$addrNum = [Convert]::ToUInt64($hex, 16)

$selector = [Windows.Devices.Bluetooth.BluetoothLEDevice]::GetDeviceSelectorFromBluetoothAddress($addrNum)
Write-Output ("SELECTOR {0}" -f $selector)
$found = Await ([Windows.Devices.Enumeration.DeviceInformation]::FindAllAsync($selector)) ([Windows.Devices.Enumeration.DeviceInformationCollection])
Write-Output ("FOUND {0}" -f $found.Count)
if ($found.Count -eq 0) { Write-Output "NO_DEVICE"; exit 1 }

$di = $found[0]
Write-Output ("NAME {0}" -f $di.Name)
Write-Output ("IsPaired={0} CanPair={1}" -f $di.Pairing.IsPaired, $di.Pairing.CanPair)

if ($di.Pairing.IsPaired) {
    Write-Output "Unpairing first..."
    $u = Await ($di.Pairing.UnpairAsync()) ([Windows.Devices.Enumeration.DeviceUnpairingResult])
    Write-Output ("UNPAIR {0}" -f $u.Status)
    Start-Sleep -Milliseconds 700
    $found = Await ([Windows.Devices.Enumeration.DeviceInformation]::FindAllAsync($selector)) ([Windows.Devices.Enumeration.DeviceInformationCollection])
    $di = $found[0]
}

Write-Output "Pairing..."
try {
    $r = Await ($di.Pairing.PairAsync()) ([Windows.Devices.Enumeration.DevicePairingResult])
    Write-Output ("PAIR {0}" -f $r.Status)
} catch {
    Write-Output ("PAIR_ERROR {0}" -f $_.Exception.Message)
}

Start-Sleep -Milliseconds 700
$found2 = Await ([Windows.Devices.Enumeration.DeviceInformation]::FindAllAsync($selector)) ([Windows.Devices.Enumeration.DeviceInformationCollection])
if ($found2.Count -gt 0) {
    Write-Output ("AFTER IsPaired={0}" -f $found2[0].Pairing.IsPaired)
}
