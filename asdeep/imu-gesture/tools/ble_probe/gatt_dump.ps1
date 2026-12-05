param(
    [string]$Address = "DD:D0:2D:67:CD:14"
)

# 用 Windows 自带 WinRT 蓝牙 API 枚举某台 BLE 设备的 GATT 服务/特征值。
# 不需要任何第三方库，Windows PowerShell 5.1 即可运行。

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
[Windows.Devices.Bluetooth.GenericAttributeProfile.GattDeviceServicesResult, Windows.Devices.Bluetooth, ContentType = WindowsRuntime] | Out-Null
[Windows.Devices.Bluetooth.GenericAttributeProfile.GattCharacteristicsResult, Windows.Devices.Bluetooth, ContentType = WindowsRuntime] | Out-Null

$hex = ($Address -replace ':', '')
$addrNum = [Convert]::ToUInt64($hex, 16)
Write-Output ("ADDR {0} = 0x{1:X}" -f $Address, $addrNum)

$dev = Await ([Windows.Devices.Bluetooth.BluetoothLEDevice]::FromBluetoothAddressAsync($addrNum)) ([Windows.Devices.Bluetooth.BluetoothLEDevice])
if (-not $dev) {
    Write-Output "NO_DEVICE: 系统里没有这个地址的已配对 BLE 设备（或当前不在范围内）"
    exit 1
}
Write-Output ("NAME {0}" -f $dev.Name)
Write-Output ("STATUS {0}" -f $dev.ConnectionStatus)
Write-Output ("ADDRTYPE {0}" -f $dev.BluetoothAddressType)
$pairing = $dev.DeviceInformation.Pairing
Write-Output ("PAIRING IsPaired={0} CanPair={1} Protection={2}" -f $pairing.IsPaired, $pairing.CanPair, $pairing.ProtectionLevel)

$res = Await ($dev.GetGattServicesAsync()) ([Windows.Devices.Bluetooth.GenericAttributeProfile.GattDeviceServicesResult])
Write-Output ("SERVICES status={0} count={1}" -f $res.Status, $res.Services.Count)
foreach ($s in $res.Services) {
    Write-Output ("SVC {0}" -f $s.Uuid)
    $cr = Await ($s.GetCharacteristicsAsync()) ([Windows.Devices.Bluetooth.GenericAttributeProfile.GattCharacteristicsResult])
    Write-Output ("   cached: status={0} count={1}" -f $cr.Status, $cr.Characteristics.Count)
    if ($cr.Status -ne 'Success' -or $cr.Characteristics.Count -eq 0) {
        try {
            $cr2 = Await ($s.GetCharacteristicsAsync([Windows.Devices.Bluetooth.BluetoothCacheMode]::Uncached)) ([Windows.Devices.Bluetooth.GenericAttributeProfile.GattCharacteristicsResult])
            Write-Output ("   uncached: status={0} count={1}" -f $cr2.Status, $cr2.Characteristics.Count)
            $cr = $cr2
        } catch {
            Write-Output ("   uncached 失败: {0}" -f $_.Exception.Message)
        }
    }
    foreach ($c in $cr.Characteristics) {
        Write-Output ("   CHR {0}  props={1}" -f $c.Uuid, $c.CharacteristicProperties)
    }
}
