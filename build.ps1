param([Parameter(Mandatory)][string]$OutputPath)

$ErrorActionPreference = 'Stop'
$output = [IO.Path]::GetFullPath($OutputPath)
New-Item -ItemType Directory -Force -Path $output | Out-Null
foreach ($name in @('配图', 'data', 'style.css')) {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $name) -Destination $output -Recurse -Force
}

$pages = [ordered]@{
    index = '首页'
    day01 = 'Day 01'
    day02 = 'Day 02'
    day03 = 'Day 03'
}
foreach ($page in $pages.Keys) {
    $body = (ConvertFrom-Markdown -LiteralPath (Join-Path $PSScriptRoot "$page.md")).Html
    $nav = foreach ($item in $pages.Keys) {
        $current = if ($item -eq $page) { ' aria-current="page"' } else { '' }
        '<a href="{0}.html"{1}>{2}</a>' -f $item, $current, $pages[$item]
    }
    $html = @"
<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>$($pages[$page]) · 机器学习</title>
<link rel="stylesheet" href="style.css">
</head>
<body>
<header><nav aria-label="课程导航">$($nav -join ' ')</nav></header>
<main>$body</main>
</body>
</html>
"@
    Set-Content -LiteralPath (Join-Path $output "$page.html") -Value $html -Encoding utf8
}
