$ErrorActionPreference = 'Stop'
$app = $null
$doc = $null
$oldName = $null
$oldInitials = $null
try {
    $app = New-Object -ComObject Word.Application
    if ($app.Documents.Count -ne 0) { throw 'Автоматизация получила приложение с открытыми документами пользователя' }
    $app.Visible = $false
    $app.DisplayAlerts = 0
    $app.AutomationSecurity = 3
    $oldName = $app.UserName
    $oldInitials = $app.UserInitials
    $app.UserName = 'Codex'
    $app.UserInitials = 'CX'
    $doc = $app.Documents.Open((Join-Path $PSScriptRoot 'probe.docx'), $false, $false)
    $doc.TrackRevisions = $true
    $before = [PSCustomObject]@{comments=$doc.Comments.Count; revisions=$doc.Revisions.Count}
    $r = $doc.Bookmarks.Item('_CodexP0127').Range
    $r.Text = 'Цель электроимпедансного исследования — определить ударный объём сердца по изменениям импеданса грудной клетки. Для этого необходимо установить связь между измеренным сигналом, электрическими свойствами тканей и изменением объёма крови в сердце.'
    $doc.Save()
    [PSCustomObject]@{before=$before; after=[PSCustomObject]@{comments=$doc.Comments.Count; revisions=$doc.Revisions.Count}; tracking=$doc.TrackRevisions} | ConvertTo-Json -Depth 4
}
finally {
    if ($null -ne $doc) { $doc.Close(0) }
    if ($null -ne $app) {
        if ($null -ne $oldName) { $app.UserName=$oldName; $app.UserInitials=$oldInitials }
        if ($app.Documents.Count -eq 0) { $app.Quit(0) }
    }
    if ($null -ne $doc) { [Runtime.InteropServices.Marshal]::ReleaseComObject($doc) | Out-Null }
    if ($null -ne $app) { [Runtime.InteropServices.Marshal]::ReleaseComObject($app) | Out-Null }
}
