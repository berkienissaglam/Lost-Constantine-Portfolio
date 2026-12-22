param(
    [string]$ProductName,

    [string]$ConfigPath
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
if (-not ('LCIdentityReader' -as [type])) {
    Add-Type -Path (Join-Path $PSScriptRoot 'IdentityReader.cs')
}

function ConvertFrom-ArrayJson([string]$Text) {
    # 5.1 preserves JSON arrays; newer engines require -NoEnumerate to do so.
    if ((Get-Command ConvertFrom-Json).Parameters.ContainsKey('NoEnumerate')) {
        $parsed = ConvertFrom-Json -InputObject $Text -NoEnumerate
    } else {
        $parsed = ConvertFrom-Json -InputObject $Text
    }
    if ($parsed -isnot [array]) { throw 'Identity registry must be a JSON array.' }
    return ,$parsed
}

function Assert-PlainPath([string]$Path) {
    $current = [IO.Path]::GetFullPath($Path)
    while ($current) {
        if (Test-Path -LiteralPath $current) {
            $item = Get-Item -LiteralPath $current -Force
            if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
                throw "Linked/reparse paths are not supported: $current"
            }
        }
        $current = [IO.Path]::GetDirectoryName($current)
    }
}

function Assert-Component([string]$Value) {
    if ([string]::IsNullOrWhiteSpace($Value) -or $Value -in '.', '..' -or
        $Value.IndexOfAny([IO.Path]::GetInvalidFileNameChars()) -ge 0 -or
        $Value.EndsWith('.') -or $Value.EndsWith(' ')) {
        throw "Invalid folder component: '$Value'"
    }
}

function Get-CollectionPlan([string]$Selection, $Config) {
    Assert-Component $Selection
    foreach ($key in 'total_output', 'listing_output', 'identity_registry', 'identity_database', 'original_input', 'destination') {
        # Reject drive-relative (C:folder) and root-relative (\folder) Windows paths.
        if (-not [IO.Path]::IsPathRooted($Config.$key) -or [IO.Path]::GetPathRoot($Config.$key).Length -lt 3) { throw "$key must be absolute" }
        Assert-PlainPath $Config.$key
    }
    $destination = [IO.Path]::GetFullPath($Config.destination).TrimEnd('\', '/')
    foreach ($source in $Config.total_output, $Config.listing_output, $Config.identity_registry, $Config.identity_database, $Config.original_input) {
        $source = [IO.Path]::GetFullPath($source).TrimEnd('\', '/')
        if ($destination -ieq $source -or $destination.StartsWith($source + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase) -or
            $source.StartsWith($destination + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
            throw 'Destination and source locations must be separate.'
        }
    }
    $matches = @(foreach ($category in Get-ChildItem -LiteralPath $Config.total_output -Directory) {
        Assert-PlainPath $category.FullName
        foreach ($product in Get-ChildItem -LiteralPath $category.FullName -Directory) {
            if ($product.Name -ieq $Selection) { $product }
        }
    })
    if ($matches.Count -ne 1) { throw "Expected one exact product '$Selection'; found $($matches.Count)." }
    $product = $matches[0]
    Assert-PlainPath $product.FullName
    $categoryName = $product.Parent.Name
    $registry = ConvertFrom-ArrayJson (Get-Content -LiteralPath $Config.identity_registry -Raw -Encoding utf8)
    if ($registry -isnot [array]) { throw 'Identity registry must be a JSON array.' }
    $owners = @($registry | Where-Object { $_.category -ieq $categoryName -and $_.product_name -ieq $product.Name })
    if ($owners.Count -ne 1) { throw "Expected one registry mapping for '$categoryName/$($product.Name)'; found $($owners.Count)." }
    $owner = $owners[0]
    Assert-Component $owner.processing_id
    $identityOwners = @($registry | Where-Object { $_.category -ieq $categoryName -and $_.processing_id -ieq $owner.processing_id })
    if ($identityOwners.Count -ne 1) { throw "Ambiguous registry identity: $categoryName/$($owner.processing_id)" }
    if (-not (Test-Path -LiteralPath $Config.identity_database -PathType Leaf)) {
        throw "Identity database missing: $($Config.identity_database)"
    }
    $rows = [LCIdentityReader]::Read($Config.identity_database, $categoryName, $owner.processing_id)
    if ($rows.Length -ne 1) { throw "Expected one SQLite reservation for '$categoryName/$($owner.processing_id)'; found $($rows.Length)." }
    $relativeSource = $rows[0][0]
    $reservedDigest = $rows[0][1]
    if ([string]::IsNullOrWhiteSpace($relativeSource) -or [IO.Path]::IsPathRooted($relativeSource)) {
        throw 'SQLite source must be a relative source path.'
    }
    $categoryRoot = [IO.Path]::GetFullPath((Join-Path $Config.original_input $categoryName)).TrimEnd('\', '/')
    $originalSource = [IO.Path]::GetFullPath((Join-Path $categoryRoot $relativeSource))
    if (-not $originalSource.StartsWith($categoryRoot + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
        throw 'SQLite source escapes the selected category.'
    }
    Assert-PlainPath $originalSource
    if (-not (Test-Path -LiteralPath $originalSource -PathType Leaf)) { throw "Original source missing: $originalSource" }
    if ($reservedDigest -notmatch '^[a-fA-F0-9]{64}$' -or
        (Get-FileHash -LiteralPath $originalSource -Algorithm SHA256).Hash -ine $reservedDigest) {
        throw "Current source differs from reserved source: $originalSource"
    }
    $matchingId = [IO.Path]::GetFileNameWithoutExtension($originalSource)
    Assert-Component $matchingId
    $showcase = Join-Path $product.FullName 'Showcase'
    Assert-PlainPath $showcase
    $visuals = @(Get-ChildItem -LiteralPath $showcase -File | Where-Object { $_.Extension -imatch '^\.(jpg|jpeg|png|webp|tif|tiff|bmp)$' })
    $files = @()
    $problems = @()
    foreach ($role in 'mockup_01', 'mockup_02', 'mockup_03', 'detail', 'collection_includes', 'real_life', 'story_card') {
        $pattern = '(^|_)' + [regex]::Escape($role) + '$'
        $found = @($visuals | Where-Object { $_.BaseName -imatch $pattern })
        if ($found.Count -ne 1) {
            $problems += "Role '$role': expected 1, found $($found.Count) [$(@($found | ForEach-Object { $_.Name }) -join ', ')]"
        } else {
            $groups = @{
                mockup_01='01 Hero Pin/01 mockup_01'; mockup_02='02 Product Carousel/01 mockup_02'
                detail='02 Product Carousel/02 detail'; collection_includes='02 Product Carousel/03 collection_includes'
                real_life='03 Story Carousel/01 real_life'; story_card='03 Story Carousel/02 story_card'
                mockup_03='03 Story Carousel/03 mockup_03'
            }
            $files += [pscustomobject]@{ role = $role; source = $found[0].FullName; name = ($groups[$role] + $found[0].Extension) }
        }
    }
    $listingFolder = Join-Path (Join-Path $Config.listing_output $categoryName) $matchingId
    Assert-PlainPath $listingFolder
    if (-not (Test-Path -LiteralPath $listingFolder -PathType Container)) {
        $problems += "Mapped listing folder missing: $listingFolder"
    } else {
        $listings = @(Get-ChildItem -LiteralPath $listingFolder -File | Where-Object { $_.Name -ieq 'LISTING.txt' })
        if ($listings.Count -ne 1) { $problems += "Expected exactly one LISTING.txt in $listingFolder; found $($listings.Count)." }
        else {
            Assert-PlainPath $listings[0].FullName
            $lines = (Get-Content -LiteralPath $listings[0].FullName -Raw -Encoding utf8).TrimStart([char]0xFEFF) -split '\r?\n'
            $headings = @(for ($i = 0; $i -lt $lines.Count; $i++) {
                if ($lines[$i].Trim() -cmatch '^PRODUCT NAME:?$') { $i }
            })
            if ($headings.Count -ne 1) { throw "Expected one PRODUCT NAME heading in $($listings[0].FullName); found $($headings.Count)." }
            $index = $headings[0] + 1
            while ($index -lt $lines.Count -and -not $lines[$index].Trim()) { $index++ }
            if ($index -ge $lines.Count -or $lines[$index].Trim().Normalize() -cne $product.Name.Normalize()) {
                throw "LISTING.txt PRODUCT NAME does not match '$($product.Name)'."
            }
            $sectionPattern = '^(ETSY TITLE|TITLE|DESCRIPTION|FULL DESCRIPTION|STORY|STORY CARD|STORY CARD HEADLINE|STORY-CARD HEADLINE|TAGS|ETSY TAGS|MATERIALS|CATEGORY|PRICE|SEO TITLE):?$'
            if ($index + 1 -lt $lines.Count -and $lines[$index + 1].Trim() -and $lines[$index + 1].Trim() -cnotmatch $sectionPattern) {
                throw 'Ambiguous multiline PRODUCT NAME in LISTING.txt.'
            }
            $files += [pscustomobject]@{ role = 'listing'; source = $listings[0].FullName; name = 'LISTING.txt' }
        }
    }
    if ($problems.Count) { throw ($problems -join [Environment]::NewLine) }
    if (@($files.name | Sort-Object -Unique).Count -ne 8) { throw 'Destination filenames collide.' }
    foreach ($file in $files) {
        Assert-PlainPath $file.source
        $file | Add-Member NoteProperty sha256 (Get-FileHash -LiteralPath $file.source -Algorithm SHA256).Hash
    }
    [pscustomobject]@{
        product = $product.Name; category = $categoryName; processing_id = $owner.processing_id
        matching_id = $matchingId; original_source = $originalSource; product_name_verified = $true
        destination = Join-Path $destination $product.Name; files = $files
    }
}

function Assert-Package($Plan, [string]$Folder) {
    Assert-PlainPath $Folder
    $metadataPaths=@('01 Hero Pin/PIN_METADATA.txt','02 Product Carousel/PIN_METADATA.txt','03 Story Carousel/PIN_METADATA.txt')
    $entries = @(Get-ChildItem -LiteralPath $Folder -Recurse -Force -File | Where-Object {
        $_.FullName.Substring($Folder.TrimEnd('\','/').Length+1).Replace('\','/') -notin $metadataPaths
    })
    if ($entries.Count -ne 8) { throw "Destination must contain exactly eight files: $Folder" }
    $allowedDirectories = @($Plan.files | ForEach-Object { Split-Path -Parent $_.name } | Where-Object { $_ } | Sort-Object -Unique)
    foreach ($directory in Get-ChildItem -LiteralPath $Folder -Recurse -Force -Directory) {
        Assert-PlainPath $directory.FullName
        $relative = $directory.FullName.Substring($Folder.TrimEnd('\','/').Length+1).Replace('\','/')
        if ($relative -notin @($allowedDirectories | ForEach-Object { $_.Replace('\','/') })) { throw 'Unexpected directory in collection package.' }
    }
    foreach ($file in $Plan.files) {
        $path = Join-Path $Folder $file.name
        Assert-PlainPath $path
        if (-not (Test-Path -LiteralPath $path -PathType Leaf) -or
            (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $file.sha256) {
            throw "Destination differs from source; nothing overwritten: $path"
        }
    }
}

function Invoke-Collection($Plan) {
    Assert-PlainPath $Plan.destination
    if (Test-Path -LiteralPath $Plan.destination) {
        Assert-Package $Plan $Plan.destination
        return 'reused'
    }
    $root = Split-Path -Parent $Plan.destination
    [void][IO.Directory]::CreateDirectory($root)
    $stage = Join-Path $root ('.lc-stage-' + [guid]::NewGuid().ToString('N'))
    [void][IO.Directory]::CreateDirectory($stage)
    try {
        foreach ($file in $Plan.files) {
            # Exclusive destination creation; never open any source for writing.
            Assert-RelativeAssetPath $file.name
            [void][IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName((Join-Path $stage $file.name)))
            $inputStream = [IO.File]::OpenRead($file.source)
            try {
                $outputStream = [IO.File]::Open((Join-Path $stage $file.name), [IO.FileMode]::CreateNew)
                try { $inputStream.CopyTo($outputStream) } finally { $outputStream.Dispose() }
            } finally { $inputStream.Dispose() }
        }
        Assert-Package $Plan $stage
        foreach ($file in $Plan.files) {
            if ((Get-FileHash -LiteralPath $file.source -Algorithm SHA256).Hash -ne $file.sha256) {
                throw "Source changed while copying: $($file.source)"
            }
        }
        # Same-root directory rename publishes a complete package; fails if target exists.
        [IO.Directory]::Move($stage, $Plan.destination)
        return 'created'
    } finally {
        if (Test-Path -LiteralPath $stage) {
            # Only this invocation's private staging folder, no recursive deletion.
            foreach ($file in $Plan.files) {
                $stagedFile = Join-Path $stage $file.name
                if (Test-Path -LiteralPath $stagedFile -PathType Leaf) { [IO.File]::Delete($stagedFile) }
            }
            foreach ($directory in @(Get-ChildItem -LiteralPath $stage -Directory | Sort-Object FullName -Descending)) {
                Assert-PlainPath $directory.FullName
                [IO.Directory]::Delete($directory.FullName)
            }
            [IO.Directory]::Delete($stage)
        }
    }
}

function Assert-RelativeAssetPath([string]$Name) {
    if ([IO.Path]::IsPathRooted($Name)) { throw 'Asset path must be relative.' }
    $parts = @($Name -split '[/\\]')
    if ($parts.Count -gt 2) { throw 'Asset path is too deep.' }
    foreach ($part in $parts) { Assert-Component $part }
    if ($parts.Count -eq 2 -and $parts[0] -notin '01 Hero Pin','02 Product Carousel','03 Story Carousel') { throw 'Unknown asset group.' }
}

if ($MyInvocation.InvocationName -ne '.') {
    try {
        if ([string]::IsNullOrWhiteSpace($ProductName)) { throw 'Specify exactly one -ProductName.' }
        $config = Get-Content -LiteralPath $ConfigPath -Raw -Encoding utf8 | ConvertFrom-Json
        $plan = Get-CollectionPlan $ProductName $config
        $status = 'validated'
        [pscustomobject]@{ status = $status; plan = $plan } | ConvertTo-Json -Depth 6
    } catch {
        Write-Error -Message $_.Exception.Message -ErrorAction Continue
        exit 1
    }
}
