param(
    [string]$Address = "DD:D0:2D:67:CD:14",
    [switch]$Repair
)

# Pair a BLE device via WinRT with an encrypted link, then re-enumerate GATT.
# Some IMU modules deny characteristic access until the link is encrypted.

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
[Windows.Devices.Enumeration.DevicePairingResult, Windows.Devices.Enumeration, ContentType = WindowsRuntime] | Out-Null
[Windows.Devices.Bluetooth.GenericAttributeProfile.GattDeviceServicesResult, Windows.Devices.Bluetooth, ContentType = WindowsRuntime] | Out-Null
[Windows.Devices.Bluetooth.GenericAttributeProfile.GattCharacteristicsResult, Windows.Devices.Bluetooth, ContentType = WindowsRuntime] | Out-Null
[Windows.Devices.Enumeration.DevicePairingProtectionLevel, Windows.Devices.Enumeration, ContentType = WindowsRuntime] | Out-Null

$hex = ($Address -replace ':', '')
$addrNum = [Convert]::ToUInt64($hex, 16)

$dev = Await ([Windows.Devices.Bluetooth.BluetoothLEDevice]::FromBluetoothAddressAsync($addrNum)) ([Windows.Devices.Bluetooth.BluetoothLEDevice])
if (-not $dev) { Write-Output "NO_DEVICE"; exit 1 }
Write-Output ("NAME {0}" -f $dev.Name)
$pairing = $dev.DeviceInformation.Pairing

if ($Repair -and $pairing.IsPaired) {
    Write-Output "Unpairing old bond..."
    $u = Await ($pairing.UnpairAsync()) ([Windows.Devices.Enumeration.DeviceUnpairingResult])
    Write-Output ("UNPAIR {0}" -f $u.Status)
    Start-Sleep -Milliseconds 800
    $dev = Await ([Windows.Devices.Bluetooth.BluetoothLEDevice]::FromBluetoothAddressAsync($addrNum)) ([Windows.Devices.Bluetooth.BluetoothLEDevice])
    $pairing = $dev.DeviceInformation.Pairing
}

if (-not $pairing.IsPaired) {
    Write-Output "Pairing (default)..."
    try {
        $r = Await ($pairing.PairAsync()) ([Windows.Devices.Enumeration.DevicePairingResult])
        Write-Output ("PAIR {0}" -f $r.Status)
    } catch {
        Write-Output ("PAIR_ERROR {0}" -f $_.Exception.Message)
    }
} else {
    Write-Output "AlreadyPaired"
}

Start-Sleep -Milliseconds 800
$dev2 = Await ([Windows.Devices.Bluetooth.BluetoothLEDevice]::FromBluetoothAddressAsync($addrNum)) ([Windows.Devices.Bluetooth.BluetoothLEDevice])
Write-Output ("STATUS {0}  IsPaired={1}  Protection={2}" -f $dev2.ConnectionStatus, $dev2.DeviceInformation.Pairing.IsPaired, $dev2.DeviceInformation.Pairing.ProtectionLevel)

$res = Await ($dev2.GetGattServicesAsync()) ([Windows.Devices.Bluetooth.GenericAttributeProfile.GattDeviceServicesResult])
Write-Output ("SERVICES status={0}" -f $res.Status)
foreach ($s in $res.Services) {
    Write-Output ("SVC {0}" -f $s.Uuid)
    $cr = Await ($s.GetCharacteristicsAsync()) ([Windows.Devices.Bluetooth.GenericAttributeProfile.GattCharacteristicsResult])
    Write-Output ("   status={0} count={1}" -f $cr.Status, $cr.Characteristics.Count)
    foreach ($c in $cr.Characteristics) {
        Write-Output ("   CHR {0}  props={1}" -f $c.Uuid, $c.CharacteristicProperties)
    }
}
