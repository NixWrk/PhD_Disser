param([string]$InputPath, [string]$WorkPath)
$ErrorActionPreference = 'Stop'
$InputPath = (Resolve-Path -LiteralPath $InputPath).Path
$WorkPath = (Resolve-Path -LiteralPath $WorkPath).Path
$app = $null
$doc = $null
try {
    $app = New-Object -ComObject Word.Application
    if ($app.Documents.Count -ne 0) { throw 'Обнаружены открытые документы пользователя; проверка остановлена.' }
    $app.Visible = $false
    $app.DisplayAlerts = 0
    $app.AutomationSecurity = 3
    $doc = $app.Documents.Open($InputPath, $false, $true)
    $view = $doc.ActiveWindow.View
    $view.Type = 3
    $view.RevisionsView = 0
    $view.ShowRevisionsAndComments = $false
    $doc.Repaginate()
    $doc.TrackRevisions = $false
    if ($doc.TablesOfContents.Count -gt 0) { $doc.TablesOfContents.Item(1).UpdatePageNumbers() }
    $doc.TrackRevisions = $true
    $cachePath = Join-Path $WorkPath 'page_cache_word.docx'
    $doc.SaveAs2($cachePath,16)
    $pages = $doc.ComputeStatistics(2)
    $report = [ordered]@{
        input=$InputPath; pages=$pages; comments=$doc.Comments.Count;
        revisions=$doc.Revisions.Count; trackRevisions=$doc.TrackRevisions;
        tablesOfContents=$doc.TablesOfContents.Count; fields=$doc.Fields.Count;
        cleanPdf=(Join-Path $WorkPath 'review_clean.pdf');
        markupPdf=(Join-Path $WorkPath 'review_markup_front.pdf')
    }
    $doc.ExportAsFixedFormat($report.cleanPdf,17,$false,0,0,1,9999,0,$true,$true,1,$true,$true,$false)
    $view.ShowRevisionsAndComments = $true
    $view.RevisionsMode = 2
    $doc.ExportAsFixedFormat($report.markupPdf,17,$false,0,3,1,27,7,$true,$true,0,$true,$true,$false)
    $report | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $WorkPath 'word_render.json') -Encoding utf8
    $report | ConvertTo-Json -Depth 4
}
finally {
    if ($null -ne $doc) { $doc.Close(0) }
    if ($null -ne $app -and $app.Documents.Count -eq 0) { $app.Quit(0) }
    if ($null -ne $doc) { [Runtime.InteropServices.Marshal]::ReleaseComObject($doc) | Out-Null }
    if ($null -ne $app) { [Runtime.InteropServices.Marshal]::ReleaseComObject($app) | Out-Null }
}
