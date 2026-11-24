param([string]$InputPath,[string]$WorkPath,[switch]$NoCacheUpdate)
$ErrorActionPreference='Stop'
$InputPath=(Resolve-Path -LiteralPath $InputPath).Path
$WorkPath=(Resolve-Path -LiteralPath $WorkPath).Path
$app=$null;$doc=$null
try {
 $app=New-Object -ComObject Word.Application
 if($app.Documents.Count -ne 0){throw 'Остановлено: новый экземпляр содержит открытые документы.'}
 $app.Visible=$false;$app.DisplayAlerts=0;$app.AutomationSecurity=3
 $doc=$app.Documents.Open($InputPath,$false,$true)
 $view=$doc.ActiveWindow.View;$view.Type=3;$view.RevisionsView=0;$view.ShowRevisionsAndComments=$false
 $doc.TrackRevisions=$false
 if(-not $NoCacheUpdate){
  foreach($f in $doc.Fields){if($f.Type -eq 12 -or $f.Type -eq 3){$null=$f.Update()}}
  $doc.Repaginate()
  if($doc.TablesOfContents.Count -gt 0){$doc.TablesOfContents.Item(1).UpdatePageNumbers()}
 }
 $doc.TrackRevisions=$true
 $doc.Repaginate()
 if(-not $NoCacheUpdate){$doc.SaveAs2((Join-Path $WorkPath 'field_cache_word.docx'),16)}
 $doc.ExportAsFixedFormat((Join-Path $WorkPath 'integrated_clean.pdf'),17,$false,0,0,1,9999,0,$true,$true,1,$true,$true,$false)
 $view.ShowRevisionsAndComments=$true;$view.RevisionsMode=2
 $doc.ExportAsFixedFormat((Join-Path $WorkPath 'integrated_markup.pdf'),17,$false,0,0,1,9999,7,$true,$true,0,$true,$true,$false)
 $report=[ordered]@{pages=$doc.ComputeStatistics(2);comments=$doc.Comments.Count;revisions=$doc.Revisions.Count;tracking=$doc.TrackRevisions;fields=$doc.Fields.Count;math=$doc.OMaths.Count;path=$InputPath;date=(Get-Date -Format o)}
 $report|ConvertTo-Json|Set-Content -LiteralPath (Join-Path $WorkPath 'word_render.json') -Encoding utf8
 $report|ConvertTo-Json
} finally {
 if($null -ne $doc){$doc.Close(0)}
 if($null -ne $app -and $app.Documents.Count -eq 0){$app.Quit(0)}
 if($null -ne $doc){[Runtime.InteropServices.Marshal]::ReleaseComObject($doc)|Out-Null}
 if($null -ne $app){[Runtime.InteropServices.Marshal]::ReleaseComObject($app)|Out-Null}
}
