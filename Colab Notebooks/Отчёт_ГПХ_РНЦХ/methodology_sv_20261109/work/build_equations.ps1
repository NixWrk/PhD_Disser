param([string]$InputPath,[string]$OutputPath)
$ErrorActionPreference='Stop'
$InputPath=(Resolve-Path -LiteralPath $InputPath).Path
$OutputPath=[IO.Path]::GetFullPath($OutputPath)
$app=$null;$doc=$null
try {
 $app=New-Object -ComObject Word.Application
 if($app.Documents.Count -ne 0){throw 'В новом экземпляре Word есть документы; остановлено.'}
 $app.Visible=$false;$app.DisplayAlerts=0;$app.AutomationSecurity=3
 $doc=$app.Documents.Open($InputPath,$false,$true)
 $names=@($doc.Bookmarks | Where-Object {$_.Name -like 'MethodEq*'} | ForEach-Object {$_.Name})
 foreach($name in $names){
  $range=$doc.Bookmarks.Item($name).Range
  $null=$doc.OMaths.Add($range)
  $range.OMaths.Item(1).BuildUp()
 }
 $doc.SaveAs2($OutputPath,16)
 $doc.ExportAsFixedFormat([IO.Path]::ChangeExtension($OutputPath,'.pdf'),17)
 [ordered]@{equations=$doc.OMaths.Count;pages=$doc.ComputeStatistics(2);path=$OutputPath}|ConvertTo-Json
} finally {
 if($null -ne $doc){$doc.Close(0)}
 if($null -ne $app -and $app.Documents.Count -eq 0){$app.Quit(0)}
 if($null -ne $doc){[Runtime.InteropServices.Marshal]::ReleaseComObject($doc)|Out-Null}
 if($null -ne $app){[Runtime.InteropServices.Marshal]::ReleaseComObject($app)|Out-Null}
}
