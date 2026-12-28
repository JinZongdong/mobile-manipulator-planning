param(
    [string]$OutputDirectory = "output\research\figures",
    [switch]$KeepVisioRaster
)

$ErrorActionPreference = "Stop"
$workspaceRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$outputRoot = [IO.Path]::GetFullPath((Join-Path $workspaceRoot $OutputDirectory))
if (-not $outputRoot.StartsWith($workspaceRoot + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase)) {
    throw "Output directory must be inside the project."
}
New-Item -ItemType Directory -Path $outputRoot -Force | Out-Null
$script:pageHeight = 6.99
$script:font = "Times New Roman"
$script:page = $null
$script:shapeCount = 0

function Set-Cell($Shape, [string]$Cell, [string]$Formula) {
    $Shape.CellsU($Cell).FormulaU = $Formula
}

function Format-Shape($Shape, [string]$Fill = "255,255,255", [string]$Stroke = "0,0,0", [double]$Weight = 0.8) {
    if ($Fill -eq "none") { Set-Cell $Shape "FillPattern" "0" }
    else {
        Set-Cell $Shape "FillPattern" "1"
        Set-Cell $Shape "FillForegnd" "RGB($Fill)"
    }
    if ($Stroke -eq "none") { Set-Cell $Shape "LinePattern" "0" }
    else {
        Set-Cell $Shape "LinePattern" "1"
        Set-Cell $Shape "LineColor" "RGB($Stroke)"
        Set-Cell $Shape "LineWeight" "$Weight pt"
    }
    Set-Cell $Shape "ShdwPattern" "0"
}

function Rect([string]$Name, [double]$X, [double]$Y, [double]$W, [double]$H, [string]$Fill = "255,255,255", [string]$Stroke = "0,0,0", [double]$Weight = 0.8) {
    $shape = $script:page.DrawRectangle($X, $script:pageHeight - $Y - $H, $X + $W, $script:pageHeight - $Y)
    $shape.NameU = $Name
    Format-Shape $shape $Fill $Stroke $Weight
    $script:shapeCount++
    return $shape
}

function Poly([string]$Name, [double[]]$Points, [string]$Fill = "none", [string]$Stroke = "0,0,0", [double]$Weight = 0.8) {
    $visioPoints = New-Object double[] $Points.Length
    for ($index = 0; $index -lt $Points.Length; $index += 2) {
        $visioPoints[$index] = $Points[$index]
        $visioPoints[$index + 1] = $script:pageHeight - $Points[$index + 1]
    }
    $shape = $script:page.DrawPolyline($visioPoints, 0)
    $shape.NameU = $Name
    Format-Shape $shape $Fill $Stroke $Weight
    $script:shapeCount++
    return $shape
}

function Line([string]$Name, [double[]]$Points, [bool]$Arrow = $false, [string]$Color = "0,0,0", [double]$Weight = 0.85, [bool]$Dashed = $false) {
    if ($Arrow) {
        # Visio exports a duplicate last vertex for DrawPolyline; SVG marker
        # orientation then differs between renderers. Use a native straight
        # last segment so the arrowhead has an unambiguous final direction.
        if ($Points.Length -gt 4) {
            $routeShape = Poly ($Name + "_Route") $Points[0..($Points.Length - 3)] "none" $Color $Weight
            if ($Dashed) { Set-Cell $routeShape "LinePattern" "2" }
        }
        $n = $Points.Length
        $shape = $script:page.DrawLine($Points[$n - 4], ($script:pageHeight - $Points[$n - 3]), $Points[$n - 2], ($script:pageHeight - $Points[$n - 1]))
        $shape.NameU = $Name
        Format-Shape $shape "none" $Color $Weight
        Set-Cell $shape "EndArrow" "4"
        Set-Cell $shape "EndArrowSize" "1"
    } else {
        $shape = Poly $Name $Points "none" $Color $Weight
    }
    if ($Dashed) { Set-Cell $shape "LinePattern" "2" }
    return $shape
}

function Text([string]$Name, [string]$Value, [double]$X, [double]$Y, [double]$W, [double]$H, [double]$Size = 11.4, [bool]$Bold = $false, [string]$Color = "0,0,0", [int]$Alignment = 1) {
    $shape = Rect $Name $X $Y $W $H "none" "none" 0
    $shape.Text = $Value
    Set-Cell $shape "Char.Font" ('FONT("' + $script:font + '")')
    Set-Cell $shape "Char.Size" "$Size pt"
    Set-Cell $shape "Char.Color" "RGB($Color)"
    Set-Cell $shape "Char.Style" $(if ($Bold) { "1" } else { "0" })
    Set-Cell $shape "Para.HorzAlign" "$Alignment"
    Set-Cell $shape "VerticalAlign" "1"
    foreach ($margin in @("LeftMargin", "RightMargin", "TopMargin", "BottomMargin")) { Set-Cell $shape $margin "0.015 in" }
    return $shape
}

function Box([string]$Name, [string]$Value, [double]$X, [double]$Y, [double]$W, [double]$H, [double]$Size = 11.4, [string]$Fill = "255,255,255", [bool]$DoubleEdges = $false) {
    $shape = Rect $Name $X $Y $W $H $Fill
    [void](Text ($Name + "_Text") $Value ($X + 0.04) ($Y + 0.02) ($W - 0.08) ($H - 0.04) $Size)
    if ($DoubleEdges) {
        [void](Line ($Name + "_LeftInner") @(($X + 0.13), $Y, ($X + 0.13), ($Y + $H)))
        [void](Line ($Name + "_RightInner") @(($X + $W - 0.13), $Y, ($X + $W - 0.13), ($Y + $H)))
    }
    return $shape
}

function Model-Cube([string]$Name, [string]$Value, [double]$X, [double]$Y, [double]$W, [double]$H, [string]$Caption) {
    $depth = 0.15
    [void](Poly ($Name + "_Top") @($X, $Y, ($X + $W - $depth), $Y, ($X + $W), ($Y + $depth), ($X + $depth), ($Y + $depth), $X, $Y) "250,250,250")
    [void](Poly ($Name + "_Side") @($X, $Y, ($X + $depth), ($Y + $depth), ($X + $depth), ($Y + $H), $X, ($Y + $H - $depth), $X, $Y) "218,218,218")
    [void](Rect ($Name + "_Front") ($X + $depth) ($Y + $depth) ($W - $depth) ($H - $depth))
    [void](Text ($Name + "_Label") $Value ($X + $depth + 0.02) ($Y + $depth + 0.02) ($W - $depth - 0.04) ($H - $depth - 0.04) 11.5)
    if ($Caption) {
        [void](Text ($Name + "_Caption") $Caption ($X - 0.16) ($Y + $H + 0.07) ($W + 0.32) 0.30 9.7)
    }
}

function Document-Icon([string]$Name, [double]$X, [double]$Y) {
    $w = 0.38; $h = 0.49; $fold = 0.105
    [void](Poly $Name @($X, $Y, ($X + $w - $fold), $Y, ($X + $w), ($Y + $fold), ($X + $w), ($Y + $h), $X, ($Y + $h), $X, $Y) "255,255,255" "0,0,0" 0.9)
    [void](Line ($Name + "_Fold") @(($X + $w - $fold), $Y, ($X + $w - $fold), ($Y + $fold), ($X + $w), ($Y + $fold)) $false "0,0,0" 0.7)
    foreach ($offset in @(0.21, 0.29, 0.37)) {
        [void](Line ($Name + "_Rule_" + $offset) @(($X + 0.075), ($Y + $offset), ($X + 0.29), ($Y + $offset)) $false "110,110,110" 0.45)
    }
}

function Robot-Scene([double]$X, [double]$Y, [double]$Scale = 2.00) {
    # Scene dimensions are taken from scene.xml. Every part uses one camera;
    # tires are circular x-z sections extruded along the physical wheel axle.
    $script:robotOriginX = $X + 0.71
    $script:robotOriginY = $Y + 1.03
    $script:robotScale = $Scale
    [void](Robot-Poly3D "Robot_Ground" @(@(-0.29,-0.26,0),@(.76,-.26,0),@(.76,.26,0),@(-.29,.26,0)) "247,249,250" "198,207,213" .35)
    foreach ($axleX in @(-.16,.16)) {
        $tag = $(if ($axleX -lt 0) { "Rear" } else { "Front" })
        Robot-Wheel ("Robot_Far_" + $tag) $axleX .18
        Robot-Box3D ("Robot_FarCarrier_" + $tag) $axleX .147 .087 .026 .012 .044 "155,170,181"
    }
    Robot-Box3D "Robot_Chassis" 0 0 .145 .21 .14 .045 "183,201,213"
    foreach ($axleX in @(-.16,.16)) {
        $tag = $(if ($axleX -lt 0) { "Rear" } else { "Front" })
        Robot-Box3D ("Robot_NearCarrier_" + $tag) $axleX -.147 .087 .026 .012 .044 "140,157,169"
        $a = Robot-Project $axleX -.128 .054; $b = Robot-Project $axleX -.205 .054
        [void](Line ("Robot_Axle_" + $tag) @($a.X,$a.Y,$b.X,$b.Y) $false "66,80,91" 1.5)
        Robot-Wheel ("Robot_Near_" + $tag) $axleX -.18
    }
    Robot-CylinderZ "Robot_Pedestal" 0 0 .19 .29 .064 "57,73,85"
    Robot-CylinderZ "Robot_Turret" 0 0 .254 .338 .057 "191,204,213"
    $shoulder = @(0.0,0.0,.29)
    $elbow = @(.08652,0.0,.55630)
    $wrist = @(.25323,0.0,.38366)
    Robot-Link "Robot_UpperArm" $shoulder $elbow .029
    Robot-Link "Robot_Forearm" $elbow $wrist .025
    Robot-Joint "Robot_Shoulder" $shoulder .045
    Robot-Joint "Robot_Elbow" $elbow .038
    Robot-Joint "Robot_WristBearing" $wrist .031
    $wx=$wrist[0]; $wz=$wrist[2]
    # The wrist box overlaps the palm; both fingers overlap the palm by .012m.
    # Inner pad surfaces meet the 60mm payload at x = wrist +/- .030m.
    Robot-Box3D "Robot_WristHousing" $wx 0 $wz .038 .040 .018 "118,137,150"
    Robot-Box3D "Robot_Palm" $wx 0 ($wz-.018) .058 .043 .010 "68,86,100"
    Robot-Box3D "Robot_FarFinger" ($wx+.042) 0 ($wz-.054) .011 .028 .038 "55,72,86"
    Robot-Box3D "Robot_FarPad" ($wx+.038) 0 ($wz-.062) .008 .024 .030 "94,110,121"
    Robot-Box3D "Robot_Payload" $wx 0 ($wz-.062) .030 .030 .030 "202,105,98"
    Robot-Box3D "Robot_NearPad" ($wx-.038) 0 ($wz-.062) .008 .024 .030 "94,110,121"
    Robot-Box3D "Robot_NearFinger" ($wx-.042) 0 ($wz-.054) .011 .028 .038 "55,72,86"
    $zone = @(for($i=0;$i -le 48;$i++){$theta=2*[Math]::PI*$i/48; Robot-Project (.55+.16*[Math]::Cos($theta)) (.16*[Math]::Sin($theta)) .002})
    [void](Robot-Polygon2D "Destination_Zone" $zone "225,237,225" "111,145,121" .45)
    Robot-Box3D "Destination_Block" .55 0 .032 .030 .030 .030 "211,176,77"
}

function Robot-Project([double]$X,[double]$Y,[double]$Z) {
    [pscustomobject]@{X=$script:robotOriginX+$script:robotScale*(.93969262*$X-.34202014*$Y);Y=$script:robotOriginY-$script:robotScale*(.10569004*$X+.29038099*$Y+.95105652*$Z)}
}

function Robot-Polygon2D([string]$Name,[object[]]$Points,[string]$Fill,[string]$Stroke="37,51,62",[double]$Weight=.55) {
    $xy=New-Object 'System.Collections.Generic.List[double]'
    foreach($p in $Points){$xy.Add([double]$p.X);$xy.Add([double]$p.Y)}
    $xy.Add([double]$Points[0].X);$xy.Add([double]$Points[0].Y)
    Poly $Name $xy.ToArray() $Fill $Stroke $Weight
}

function Robot-Poly3D([string]$Name,[object[]]$Vertices,[string]$Fill,[string]$Stroke="37,51,62",[double]$Weight=.55) {
    $points=@(foreach($v in $Vertices){Robot-Project $v[0] $v[1] $v[2]})
    Robot-Polygon2D $Name $points $Fill $Stroke $Weight
}

function Robot-Shade([string]$Color,[double]$Factor) {
    (($Color.Split(',')|ForEach-Object{[Math]::Min(255,[Math]::Round([double]$_*$Factor))}) -join ',')
}

function Robot-Box3D([string]$Name,[double]$X,[double]$Y,[double]$Z,[double]$HX,[double]$HY,[double]$HZ,[string]$Color) {
    [void](Robot-Poly3D ($Name+"_Left") @(@(($X-$HX),($Y-$HY),($Z-$HZ)),@(($X-$HX),($Y+$HY),($Z-$HZ)),@(($X-$HX),($Y+$HY),($Z+$HZ)),@(($X-$HX),($Y-$HY),($Z+$HZ))) (Robot-Shade $Color .86))
    [void](Robot-Poly3D ($Name+"_Near") @(@(($X-$HX),($Y-$HY),($Z-$HZ)),@(($X+$HX),($Y-$HY),($Z-$HZ)),@(($X+$HX),($Y-$HY),($Z+$HZ)),@(($X-$HX),($Y-$HY),($Z+$HZ))) $Color)
    [void](Robot-Poly3D ($Name+"_Top") @(@(($X-$HX),($Y-$HY),($Z+$HZ)),@(($X+$HX),($Y-$HY),($Z+$HZ)),@(($X+$HX),($Y+$HY),($Z+$HZ)),@(($X-$HX),($Y+$HY),($Z+$HZ))) (Robot-Shade $Color 1.13))
}

function Robot-Cross($O,$A,$B){($A.X-$O.X)*($B.Y-$O.Y)-($A.Y-$O.Y)*($B.X-$O.X)}
function Robot-Hull([object[]]$Points) {
    $sorted=@($Points|Sort-Object X,Y)
    $lo=New-Object 'System.Collections.Generic.List[object]';$hi=New-Object 'System.Collections.Generic.List[object]'
    foreach($p in $sorted){while($lo.Count -ge 2 -and (Robot-Cross $lo[$lo.Count-2] $lo[$lo.Count-1] $p) -le 1e-12){$lo.RemoveAt($lo.Count-1)};$lo.Add($p)}
    for($i=$sorted.Count-1;$i -ge 0;$i--){$p=$sorted[$i];while($hi.Count -ge 2 -and (Robot-Cross $hi[$hi.Count-2] $hi[$hi.Count-1] $p) -le 1e-12){$hi.RemoveAt($hi.Count-1)};$hi.Add($p)}
    $lo.RemoveAt($lo.Count-1);$hi.RemoveAt($hi.Count-1)
    @($lo.ToArray())+@($hi.ToArray())
}

function Robot-Wheel([string]$Name,[double]$X,[double]$Y) {
    $all=@();$near=@();$hub=@();$ring=@()
    foreach($yf in @(($Y-.025),($Y+.025))){for($i=0;$i -lt 40;$i++){$t=2*[Math]::PI*$i/40;$all+=Robot-Project ($X+.053*[Math]::Cos($t)) $yf (.054+.053*[Math]::Sin($t))}}
    [void](Robot-Polygon2D ($Name+"_Tread") @(Robot-Hull $all) "54,67,77")
    $faceY=$Y-.025
    for($i=0;$i -lt 40;$i++){$t=2*[Math]::PI*$i/40;$c=[Math]::Cos($t);$s=[Math]::Sin($t);$near+=Robot-Project ($X+.053*$c) $faceY (.054+.053*$s);$hub+=Robot-Project ($X+.020*$c) ($faceY-.001) (.054+.020*$s);$ring+=Robot-Project ($X+.040*$c) ($faceY-.001) (.054+.040*$s)}
    [void](Robot-Polygon2D ($Name+"_Sidewall") $near "38,49,59")
    [void](Robot-Polygon2D ($Name+"_SidewallRing") $ring "none" "89,105,116" .35)
    [void](Robot-Polygon2D ($Name+"_Hub") $hub "188,202,213" "31,46,57" .45)
    $p=Robot-Project $X ($faceY-.002) .054
    $r=.006*$script:robotScale
    $bolt=$script:page.DrawOval(($p.X-$r),($script:pageHeight-$p.Y-$r),($p.X+$r),($script:pageHeight-$p.Y+$r));$bolt.NameU=$Name+"_AxleBolt";Format-Shape $bolt "60,79,93" "none"
}

function Robot-CylinderZ([string]$Name,[double]$X,[double]$Y,[double]$Z0,[double]$Z1,[double]$R,[string]$Color) {
    $all=@();$top=@()
    foreach($z in @($Z0,$Z1)){for($i=0;$i -lt 40;$i++){$t=2*[Math]::PI*$i/40;$p=Robot-Project ($X+$R*[Math]::Cos($t)) ($Y+$R*[Math]::Sin($t)) $z;$all+=$p;if($z -eq $Z1){$top+=$p}}}
    [void](Robot-Polygon2D ($Name+"_Body") @(Robot-Hull $all) $Color)
    [void](Robot-Polygon2D ($Name+"_Top") $top (Robot-Shade $Color 1.17))
}

function Robot-Link([string]$Name,[double[]]$A,[double[]]$B,[double]$R) {
    $p=Robot-Project $A[0] $A[1] $A[2];$q=Robot-Project $B[0] $B[1] $B[2];$width=2*$R*$script:robotScale*72
    [void](Line ($Name+"_Outline") @($p.X,$p.Y,$q.X,$q.Y) $false "39,55,67" ($width+.85))
    [void](Line ($Name+"_Body") @($p.X,$p.Y,$q.X,$q.Y) $false "228,235,240" ($width-.45))
}

function Robot-Joint([string]$Name,[double[]]$Position,[double]$Radius) {
    $p=Robot-Project $Position[0] $Position[1] $Position[2];$r=$Radius*$script:robotScale
    $joint=$script:page.DrawOval(($p.X-$r),($script:pageHeight-$p.Y-$r),($p.X+$r),($script:pageHeight-$p.Y+$r));$joint.NameU=$Name+"_Housing";Format-Shape $joint "67,85,99" "30,45,56" .5
    $r*=.56;$cap=$script:page.DrawOval(($p.X-$r),($script:pageHeight-$p.Y-$r),($p.X+$r),($script:pageHeight-$p.Y+$r));$cap.NameU=$Name+"_Cap";Format-Shape $cap "198,211,221" "30,45,56" .35
}

function Draw-Diagram([string]$Language) {
    $isChinese = $Language -eq "CN"
    $script:font = $(if ($isChinese) { "SimSun" } else { "Times New Roman" })
    $labels = if ($isChinese) {
        @{
            Input1 = "语言指令"; Input2 = "场景状态"; Input3 = "载荷与臂姿"; Input4 = "轮地状态"
            Core = "U-B4.4`n力学核心"; CoreCaption = "经标定的载荷—侧滑边界"
            R1 = "U-B4.9-R1`n软件发布"; R1Caption = "接口检查与独立复现材料"
            Title = "Proposed U-B4"; Subtitle = "力学引导的动作选择"
            Candidate = "任务与停车位`n候选集合"; Geometry = "几何与逆运动学`n可行性检查"
            Connection = "量化鲁棒的`n起点连接"; Prediction = "轮载与侧滑`n预测及速度搜索"
            Bounds = "不确定性与适用域验证"; Action = "已验证的路线与速度"
            Evidence = "任务与状态证据"; Calibrated = "标定模型与边界"; Release = "发布检查"
            Loop = "U-B4.9：执行反馈与恢复"; Execute = "执行动作`n导航·抓取`n运输·放置"
            Feedback = "执行反馈"; Measurements = "轮载与侧滑`n接触与载荷`n观测有效性"
            Decision = "动作通过`n后置验证？"; Yes = "是"; No = "否"
            Next = "下个目标`n或完成任务"; Recovery = "有界恢复`n减速、换路、重新观测"
            Update = "更新状态`n与规划约束"; Stop = "安全停止"; Exhausted = "候选耗尽"
            Retry = "新约束与重规划"; Plant = "MuJoCo 移动操作平台"
            Reject = "不通过：换候选"; Admissible = "通过"; Remaining = "仍有未完成目标"
            Footer = "版本关系：U-B4.4 力学模型 → U-B4.9 完整闭环 → U-B4.9-R1 软件发布。"
            Scope = "验证条件：MuJoCo；真值降级观测；辅助运输。"
        }
    } else {
        @{
            Input1 = "Instruction"; Input2 = "Scene state"; Input3 = "Load / arm"; Input4 = "Wheel state"
            Core = "U-B4.4`nMechanics core"; CoreCaption = "Calibrated load–slip boundary"
            R1 = "U-B4.9-R1`nSoftware release"; R1Caption = ""
            Title = "Proposed U-B4"; Subtitle = "Mechanics-guided action selection"
            Candidate = "Task and parking`ncandidates"; Geometry = "Geometry / IK`nfeasibility"
            Connection = "Quantization-robust`nstart connection"; Prediction = "Wheel-load / slip`nprediction + speed search"
            Bounds = "Uncertainty and validity bounds"; Action = "Verified route and speed"
            Evidence = "Task and state evidence"; Calibrated = "Calibration + limits"; Release = "Release checks"
            Loop = "U-B4.9: Execution feedback and recovery"; Execute = "Execute action`nNavigate / manipulate"
            Feedback = "Execution feedback"; Measurements = "Wheel load / slip`nContact / payload`nObservation validity"
            Decision = "Action`nverified?"; Yes = "yes"; No = "no"
            Next = "Next target /`ncomplete"; Recovery = "Bounded recovery`nReplan / reobserve"
            Update = "Update state`nand constraints"; Stop = "Safe stop"; Exhausted = "exhausted"
            Retry = "Replan with updated constraints"; Plant = "MuJoCo mobile manipulation"
            Reject = "reject / revise"; Admissible = "admissible"; Remaining = "targets remain"
            Footer = "U-B4.4: mechanics → U-B4.9: closed-loop system → U-B4.9-R1: software release."
            Scope = "Validation scope: MuJoCo; truth-based fallback observations; assisted carry."
        }
    }
    $baseFont = $(if ($isChinese) { 10.3 } else { 11.3 })
    $script:page = $document.Pages.Add()
    $script:page.Name = $(if ($isChinese) { "中文流程图" } else { "Paper figure EN" })
    $script:page.PageSheet.CellsU("PageWidth").FormulaU = "11.9 in"
    $script:page.PageSheet.CellsU("PageHeight").FormulaU = "$script:pageHeight in"

    # Backgrounds first: flat paper figure, restrained color, fine black rules.
    [void](Rect "White_Paper_Background" 0 0 11.90 8.05 "255,255,255" "none")
    [void](Rect "Input_Evidence_Band" 1.50 1.12 0.72 2.97 "248,214,211" "none")
    [void](Rect "Action_Selection_Panel" 5.18 1.58 6.20 2.61 "245,245,245" "0,0,0" 0.75)
    $enclosure = Rect "Execution_Recovery_Enclosure" 0.32 4.48 11.08 2.92 "none" "0,112,145" 1.7
    Set-Cell $enclosure "LinePattern" "2"
    Set-Cell $enclosure "Rounding" "0.14 in"

    # Connectors are placed beneath node text and manually routed orthogonally.
    foreach ($rowY in @(1.52, 2.22, 2.92, 3.62)) {
        [void](Line ("Input_Link_" + $rowY) @(1.34, $rowY, 1.62, $rowY))
        [void](Line ("Evidence_Link_" + $rowY) @(2.00, $rowY, 2.44, $rowY))
    }
    [void](Line "Evidence_Aggregator" @(2.44, 1.52, 2.44, 3.62))
    [void](Line "Evidence_To_Candidate" @(2.44, 3.18, 2.88, 3.18) $true)
    [void](Line "Candidate_To_Geometry" @(4.55, 3.18, 5.45, 3.18) $true)
    [void](Line "Geometry_To_Connection" @(6.29, 2.88, 6.29, 2.48) $true)
    [void](Line "Connection_To_Prediction" @(7.14, 2.19, 8.04, 2.19) $true)
    [void](Line "Prediction_To_Bounds" @(9.42, 2.48, 9.42, 2.89) $true)
    # Invalid candidates return to candidate search instead of entering execution.
    [void](Line "Rejected_Candidate_Return_Right" @(8.04, 3.17, 7.65, 3.17, 7.65, 2.65, 6.37, 2.65))
    $bridgeReject = $script:page.DrawArcByThreePoints(6.37, ($script:pageHeight - 2.65), 6.21, ($script:pageHeight - 2.65), 6.29, ($script:pageHeight - 2.57))
    $bridgeReject.NameU = "Rejected_Candidate_Crossing_Bridge"
    Format-Shape $bridgeReject "none" "0,0,0" 0.85
    [void](Line "Rejected_Candidate_Return_Left" @(6.21, 2.65, 3.71, 2.65, 3.71, 2.87) $true)
    [void](Line "Bounds_To_Action" @(9.42, 3.45, 9.42, 3.83, 7.11, 3.83) $true)
    [void](Line "Mechanics_Model_Link" @(4.58, 0.66, 4.84, 0.66, 4.84, 1.73, 9.42, 1.73, 9.42, 1.90) $true)
    [void](Line "Release_Hardening_Link" @(11.38, 1.60, 11.66, 1.60, 11.66, 0.66, 11.00, 0.66) $true)
    [void](Line "Verified_Action_To_Execution" @(6.00, 4.08, 6.00, 4.80, 3.58, 4.80, 3.58, 5.14) $true)
    [void](Line "Execution_To_Feedback" @(4.30, 5.49, 4.98, 5.49) $true)
    [void](Line "Feedback_To_Decision" @(6.91, 5.49, 7.47, 5.49) $true)
    [void](Line "Decision_Yes_To_Next" @(9.12, 5.49, 9.89, 5.49) $true)
    [void](Line "Decision_No_To_Recovery" @(8.30, 6.10, 8.30, 6.47) $true)
    [void](Line "Recovery_To_Update" @(7.40, 6.76, 6.72, 6.76) $true)
    [void](Line "Recovery_Exhausted_To_Stop" @(9.20, 6.76, 10.04, 6.76) $true)
    # A successfully completed target starts another candidate search only if
    # targets remain. The shared return joins the rejection bus at a black dot.
    [void](Line "Next_Target_Return_Outer" @(11.09, 5.49, 11.65, 5.49, 11.65, 2.65, 9.50, 2.65))
    $bridgeNext = $script:page.DrawArcByThreePoints(9.50, ($script:pageHeight - 2.65), 9.34, ($script:pageHeight - 2.65), 9.42, ($script:pageHeight - 2.57))
    $bridgeNext.NameU = "Next_Target_Crossing_Bridge"
    Format-Shape $bridgeNext "none" "0,0,0" 0.85
    [void](Line "Next_Target_Return_Join" @(9.34, 2.65, 7.65, 2.65))
    $joinDot = $script:page.DrawOval(7.63, ($script:pageHeight - 2.67), 7.67, ($script:pageHeight - 2.63))
    $joinDot.NameU = "Candidate_Return_Junction"
    Format-Shape $joinDot "0,0,0" "none"
    # Return lane stays between the execution nodes; native arc bridges denote
    # crossings without junctions, so the loop never disappears under a node.
    [void](Line "Constraint_Update_Return_Lower" @(4.94, 6.76, 4.64, 6.76, 4.64, 5.57))
    $bridgeFeedback = $script:page.DrawArcByThreePoints(4.64, ($script:pageHeight - 5.57), 4.64, ($script:pageHeight - 5.41), 4.72, ($script:pageHeight - 5.49))
    $bridgeFeedback.NameU = "Feedback_Crossing_Bridge"
    Format-Shape $bridgeFeedback "none" "0,0,0" 0.85
    [void](Line "Constraint_Update_Return_Middle" @(4.64, 5.41, 4.64, 4.88))
    $bridgeAction = $script:page.DrawArcByThreePoints(4.64, ($script:pageHeight - 4.88), 4.64, ($script:pageHeight - 4.72), 4.72, ($script:pageHeight - 4.80))
    $bridgeAction.NameU = "Action_Crossing_Bridge"
    Format-Shape $bridgeAction "none" "0,0,0" 0.85
    [void](Line "Constraint_Update_To_Candidate" @(4.64, 4.72, 4.64, 3.40, 4.55, 3.40) $true)
    [void](Line "Execution_To_Plant" @(2.75, 5.49, 1.59, 5.49, 1.59, 5.71) $true)

    # Inputs: small label strips and folded-sheet symbols, following the reference.
    $inputText = @($labels.Input1, $labels.Input2, $labels.Input3, $labels.Input4)
    for ($row = 0; $row -lt 4; $row++) {
        $y = 1.28 + $row * 0.70
        [void](Box ("Input_Label_" + $row) $inputText[$row] 0.36 $y 0.98 0.47 $baseFont)
        Document-Icon ("Input_Document_" + $row) 1.62 ($y - 0.01)
    }
    [void](Poly "Evidence_Chevron" @(1.50, 3.98, 4.22, 3.98, 4.43, 4.16, 4.22, 4.34, 1.50, 4.34, 1.50, 3.98) "248,214,211" "none")
    [void](Text "Evidence_Caption" $labels.Evidence 1.62 4.00 2.55 0.29 $baseFont)

    Model-Cube "Mechanics_Model" $labels.Core 3.10 0.28 1.48 0.75 $labels.CoreCaption
    Model-Cube "Released_Software" $labels.R1 9.42 0.21 1.58 0.64 ""
    [void](Text "Model_Link_Caption" $labels.Calibrated 3.03 1.43 1.73 0.23 9.4)
    [void](Text "Release_Link_Caption" $labels.Release 10.98 0.33 0.77 0.24 8.5)
    [void](Text "Rejected_Candidate_Caption" $labels.Reject 6.62 2.68 1.00 0.18 8.4)
    [void](Text "Admissible_Action_Caption" $labels.Admissible 7.42 3.57 1.00 0.19 8.7)
    $nextTargetCaption = Text "Next_Target_Return_Caption" $labels.Remaining 11.27 3.48 1.08 0.16 8.4
    Set-Cell $nextTargetCaption "Angle" "90 deg"

    # Small native model-curve sketches play the role of evidence thumbnails.
    [void](Rect "Model_Curve_Thumbnail" 3.07 1.82 1.53 0.66 "255,255,255" "0,0,0" 0.55)
    [void](Line "Load_Axes" @(3.18, 1.96, 3.18, 2.36, 3.72, 2.36) $false "70,70,70" 0.45)
    [void](Line "Load_Curve" @(3.19, 2.05, 3.34, 2.08, 3.47, 2.14, 3.60, 2.24, 3.70, 2.32) $false "31,78,121" 0.85)
    [void](Line "Slip_Axes" @(3.89, 1.96, 3.89, 2.36, 4.45, 2.36) $false "70,70,70" 0.45)
    [void](Line "Slip_Curve" @(3.90, 2.33, 4.04, 2.31, 4.18, 2.26, 4.32, 2.15, 4.44, 2.02) $false "182,95,89" 0.85)
    [void](Text "Load_Curve_Label" $(if ($isChinese) { "轮载" } else { "load" }) 3.30 1.84 0.38 0.18 7.8)
    [void](Text "Slip_Curve_Label" $(if ($isChinese) { "侧滑" } else { "slip" }) 4.02 1.84 0.38 0.18 7.8)
    [void](Text "Model_Curve_Schematic_Label" $(if ($isChinese) { "模型响应示意" } else { "Model response (schematic)" }) 3.00 2.50 1.67 0.18 8.0)

    # Subtle offset header, rather than rounded presentation cards.
    [void](Poly "Method_Header_Shadow" @(5.25, 1.00, 11.16, 1.00, 11.16, 1.58, 8.21, 1.72, 5.25, 1.58, 5.25, 1.00) "218,218,218" "none")
    [void](Poly "Method_Header" @(5.18, 0.93, 11.09, 0.93, 11.09, 1.51, 8.14, 1.65, 5.18, 1.51, 5.18, 0.93) "220,234,246" "0,0,0" 1.0)
    [void](Text "Method_Title" $labels.Title 5.34 0.98 5.60 0.26 18.0)
    [void](Text "Method_Subtitle" $labels.Subtitle 5.34 1.28 5.60 0.21 10.0)

    [void](Box "Task_Parking_Candidates" $labels.Candidate 2.88 2.87 1.67 0.63 $baseFont)
    [void](Box "Geometry_IK" $labels.Geometry 5.45 2.88 1.69 0.60 $baseFont)
    [void](Box "Robust_Connection" $labels.Connection 5.45 1.90 1.69 0.58 $baseFont)
    [void](Box "Mechanics_Prediction" $labels.Prediction 8.04 1.90 2.75 0.58 $baseFont)
    [void](Box "Model_Validity" $labels.Bounds 8.04 2.89 2.75 0.56 $baseFont "255,255,255" $true)
    [void](Box "Verified_Action" $labels.Action 4.90 3.61 2.21 0.47 $baseFont "220,234,246")

    # Native robot, feedback packet and decision symbol in the lower dashed loop.
    [void](Rect "Loop_Title_White" 7.30 4.34 3.90 0.30 "255,255,255" "none")
    [void](Text "Loop_Title" $labels.Loop 7.35 4.35 3.80 0.28 $(if ($isChinese) { 12.0 } else { 12.1 }))
    Robot-Scene 0.61 5.73
    [void](Text "Plant_Caption" $labels.Plant 0.53 7.07 2.38 0.23 9.4)
    [void](Box "Action_Execution" $labels.Execute 2.75 5.14 1.55 0.70 $(if ($isChinese) { 9.8 } else { 10.9 }))
    [void](Rect "Feedback_Packet" 4.98 5.00 1.93 1.01 "255,255,255")
    [void](Rect "Feedback_Packet_Header" 4.98 5.00 1.93 0.31 "239,239,239")
    [void](Text "Feedback_Header" $labels.Feedback 5.04 5.02 1.81 0.27 $baseFont)
    [void](Text "Feedback_Contents" $labels.Measurements 5.06 5.35 1.77 0.61 $(if ($isChinese) { 9.8 } else { 10.2 }))
    [void](Poly "Verification_Diamond" @(8.30, 4.88, 9.12, 5.49, 8.30, 6.10, 7.47, 5.49, 8.30, 4.88) "255,255,255")
    [void](Text "Verification_Diamond_Text" $labels.Decision 7.77 5.14 1.06 0.66 $baseFont)
    [void](Text "Yes_Label" $labels.Yes 9.23 5.14 0.40 0.24 10.4)
    [void](Text "No_Label" $labels.No 8.35 6.13 0.34 0.25 10.4)
    [void](Box "Next_Target_Complete" $labels.Next 9.89 5.17 1.20 0.64 $baseFont)
    [void](Box "Bounded_Recovery" $labels.Recovery 7.40 6.47 1.80 0.60 $(if ($isChinese) { 9.8 } else { 10.5 }) "248,226,223")
    [void](Box "State_Constraint_Update" $labels.Update 4.94 6.47 1.78 0.60 $baseFont "220,234,246")
    [void](Box "Safe_Stop" $labels.Stop 10.04 6.54 1.05 0.45 $baseFont)
    [void](Text "Exhausted_Label" $labels.Exhausted 9.16 6.33 0.88 0.24 9.3)
    [void](Text "Version_Footnote" $labels.Footer 0.45 7.56 10.98 0.23 9.6)
    [void](Text "Scope_Footnote" $labels.Scope 0.45 7.83 10.98 0.18 9.0)

    # Stable export options use Visio's installed native rendering engine.
    $suffix = $(if ($isChinese) { "_zh" } else { "" })
    $script:page.Export((Join-Path $outputRoot ("proposed_ub4_method_visio" + $suffix + ".svg")))
    $script:page.Export((Join-Path $outputRoot ("proposed_ub4_method_visio" + $suffix + ".png")))
}

function Move-Shape($Shape,[double]$X,[double]$Y,[double]$W,[double]$H) {
    Set-Cell $Shape "Width" "$W in";Set-Cell $Shape "Height" "$H in"
    $Shape.CellsU("PinX").ResultIU=$X+$W/2
    $Shape.CellsU("PinY").ResultIU=$script:pageHeight-$Y-$H/2
}

function Update-Text([string]$Name,[string]$Value,[double]$X,[double]$Y,[double]$W,[double]$H,[double]$Size) {
    $s=$script:page.Shapes.ItemU($Name);$s.Text=$Value
    Move-Shape $s $X $Y $W $H
    Set-Cell $s "Char.Size" "$Size pt"
    Set-Cell $s "Char.Font" ('FONT("'+$script:font+'")')
}

function Update-Box([string]$Name,[string]$Value,[double]$X,[double]$Y,[double]$W,[double]$H,[double]$Size) {
    Move-Shape ($script:page.Shapes.ItemU($Name)) $X $Y $W $H
    Update-Text ($Name+"_Text") $Value ($X+.04) ($Y+.02) ($W-.08) ($H-.04) $Size
}

function Icon-Circle([string]$Name,[double]$X,[double]$Y,[double]$Radius,[string]$Fill="255,255,255",[string]$Stroke="46,66,82") {
    $s=$script:page.DrawOval(($X-$Radius),($script:pageHeight-$Y-$Radius),($X+$Radius),($script:pageHeight-$Y+$Radius));$s.NameU=$Name;Format-Shape $s $Fill $Stroke .65
}

function State-Icon([int]$Kind,[double]$X,[double]$Y,[double]$Scale = 1.0) {
    $n="Input_Icon_"+$Kind;$ink="46,66,82";$blue="39,88,124";$light="225,234,241"
    switch($Kind) {
        0 {
            [void](Poly ($n+"_Speech") @($X,$Y,($X+.43),$Y,($X+.43),($Y+.30),($X+.22),($Y+.30),($X+.11),($Y+.41),($X+.11),($Y+.30),$X,($Y+.30),$X,$Y) "255,255,255" $ink .75)
            foreach($dx in @(.10,.21,.32)){Icon-Circle ($n+"_Dot"+$dx) ($X+$dx) ($Y+.145) .018 $blue $blue}
        }
        1 {
            [void](Rect ($n+"_Map") $X $Y .43 .37 "255,255,255" $ink .75)
            [void](Line ($n+"_Route") @(($X+.06),($Y+.29),($X+.17),($Y+.29),($X+.17),($Y+.10),($X+.35),($Y+.10)) $false $blue .75)
            [void](Rect ($n+"_Obstacle") ($X+.26) ($Y+.22) .10 .08 "202,211,219" $ink .45)
            Icon-Circle ($n+"_Target") ($X+.35) ($Y+.10) .027 "194,106,99" "194,106,99"
            Icon-Circle ($n+"_Start") ($X+.06) ($Y+.29) .025 $light $ink
        }
        2 {
            [void](Rect ($n+"_Base") ($X+.015) ($Y+.29) .14 .065 $light $ink .65)
            [void](Line ($n+"_Arm") @(($X+.08),($Y+.29),($X+.13),($Y+.065),($X+.29),($Y+.14),($X+.34),($Y+.22)) $false $ink 1.8)
            Icon-Circle ($n+"_Joint") ($X+.13) ($Y+.065) .035 $light $ink
            [void](Rect ($n+"_Palm") ($X+.29) ($Y+.21) .10 .035 $ink $ink .4)
            [void](Line ($n+"_Fingers") @(($X+.29),($Y+.245),($X+.29),($Y+.33),($X+.39),($Y+.33),($X+.39),($Y+.245)) $false $ink .7)
            [void](Rect ($n+"_Load") ($X+.312) ($Y+.26) .055 .055 "194,106,99" $ink .4)
        }
        3 {
            Icon-Circle ($n+"_Tire") ($X+.21) ($Y+.16) .135 "255,255,255" $ink
            Icon-Circle ($n+"_Hub") ($X+.21) ($Y+.16) .050 $light $ink
            [void](Line ($n+"_Ground") @($X,($Y+.33),($X+.43),($Y+.33)) $false $ink .7)
            [void](Line ($n+"_Normal") @(($X+.21),($Y+.41),($X+.21),($Y+.29)) $true $blue .7)
            foreach($dx in @(.035,.125,.305,.395)){[void](Line ($n+"_Hatch"+$dx) @(($X+$dx),($Y+.33),($X+$dx-.035),($Y+.375)) $false "142,157,169" .45)}
        }
    }
    # Uniform native-shape scaling preserves circular hubs and orthogonal lines.
    if ([Math]::Abs($Scale - 1.0) -gt .00001) {
        $originY = $script:pageHeight - $Y
        foreach ($s in $script:page.Shapes) {
            if (-not $s.NameU.StartsWith($n + "_", [StringComparison]::Ordinal)) { continue }
            $px = $X + $Scale * ($s.CellsU("PinX").ResultIU - $X)
            $py = $originY + $Scale * ($s.CellsU("PinY").ResultIU - $originY)
            $s.CellsU("Width").ResultIU *= $Scale
            $s.CellsU("Height").ResultIU *= $Scale
            $s.CellsU("PinX").ResultIU = $px
            $s.CellsU("PinY").ResultIU = $py
        }
    }
}

function Refine-ExistingPage($Page,[bool]$Chinese) {
    $script:page=$Page;$script:font=$(if($Chinese){"SimSun"}else{"Times New Roman"})
    $originalHeight=$Page.PageSheet.CellsU("PageHeight").ResultIU
    $removePrefixes=@("ClosedLoop_","Robot_","Destination_","Input_Document_","Input_Icon_","Input_Evidence_Band","Evidence_Chevron","Evidence_Caption","Method_Header","Released_Software_","Release_Hardening_Link","Release_Link_Caption","Mechanics_Model_","Model_Curve_","Load_Axes","Load_Curve","Slip_Axes","Slip_Curve","Model_Link_Caption","Refined_",
        "Input_Link_","Evidence_Link_","Evidence_Aggregator","Evidence_To_Candidate","Candidate_To_Geometry","Geometry_To_Connection","Connection_To_Prediction","Prediction_To_Bounds","Rejected_Candidate_Return_","Rejected_Candidate_Crossing_Bridge","Bounds_To_Action","Verified_Action_To_Execution","Next_Target_Return_Outer","Next_Target_Return_Join","Next_Target_Crossing_Bridge","Candidate_Return_Junction","Constraint_Update_","Feedback_Crossing_Bridge","Action_Crossing_Bridge","Execution_To_","Feedback_To_Decision","Decision_Yes_To_Next","Decision_No_To_Recovery","Recovery_To_Update","Recovery_Exhausted_To_Stop","Model_Validity_LeftInner","Model_Validity_RightInner")
    for($i=$Page.Shapes.Count;$i -ge 1;$i--){
        $s=$Page.Shapes.Item($i)
        # The first drawing left two auto-named shoulder/elbow circles behind.
        # Remove only those exact empty .114in circles; keep unrelated edits.
        $legacyJoint=$false
        if($s.NameU.StartsWith("Sheet.") -and [string]::IsNullOrWhiteSpace([string]$s.Text)){
            $w=$s.CellsU("Width").ResultIU;$h=$s.CellsU("Height").ResultIU
            $px=$s.CellsU("PinX").ResultIU;$py=$originalHeight-$s.CellsU("PinY").ResultIU
            if([Math]::Abs($w-.114) -lt .00001 -and [Math]::Abs($h-.114) -lt .00001){
                $legacyJoint=([Math]::Abs($px-1.33) -lt .00001 -and [Math]::Abs($py-5.90) -lt .00001) -or ([Math]::Abs($px-1.77) -lt .00001 -and [Math]::Abs($py-5.79) -lt .00001)
            }
        }
        if($legacyJoint){[void]$s.Delete();continue}
        foreach($prefix in $removePrefixes){if($s.NameU.StartsWith($prefix,[StringComparison]::Ordinal)){[void]$s.Delete();break}}
    }
    # The document and page identities stay intact; only their native layout is
    # compacted. Text is not scaled with the page: each tier has a fixed size.
    $Page.PageSheet.CellsU("PageHeight").FormulaU="$script:pageHeight in"
    Move-Shape ($Page.Shapes.ItemU("White_Paper_Background")) 0 0 11.90 $script:pageHeight
    $bodySize=10.5;$captionSize=9.0;$connectorWeight=.85
    [void](Text "Refined_Overall_Title" "Proposed U-B4" .36 .20 2.34 .30 16.0)
    [void](Text "Refined_Overall_Subtitle" $(if($Chinese){"任务条件下的移动操作"}else{"Task-conditioned mobile manipulation"}) .36 .56 2.35 .20 $captionSize)
    [void](Text "Refined_Input_Stage" $(if($Chinese){"1  任务与状态输入"}else{"1  Task and state input"}) .36 .80 2.22 .23 12.0)
    $inputs=if($Chinese){@("语言指令","场景状态","载荷与臂姿","轮地状态")}else{@("Instruction","Scene state","Load / arm","Wheel state")}
    for($k=0;$k -lt 4;$k++){
        $y=1.10+.55*$k;$cy=$y+.24
        Update-Box ("Input_Label_"+$k) $inputs[$k] .36 $y .98 .48 $bodySize
        State-Icon $k 1.60 $y 1.20
        [void](Line ("Input_Link_"+$k) @(1.34,$cy,1.60,$cy) $false "0,0,0" $connectorWeight)
        [void](Line ("Evidence_Link_"+$k) @(2.12,$cy,2.40,$cy) $false "0,0,0" $connectorWeight)
    }
    [void](Line "Evidence_Aggregator" @(2.40,1.34,2.40,2.99) $false "0,0,0" $connectorWeight)
    [void](Text "Refined_State_Representation" $(if($Chinese){"任务目标、场景、载荷、臂姿与轮地状态"}else{"Task, scene, payload, arm and wheel state"}) .38 3.35 3.75 .20 $captionSize)

    # Release identity is an annotation, rather than an online control step.
    [void](Rect "Released_Software_Checklist" 9.53 .16 .456 .576 "255,255,255" "46,66,82" .75)
    for($i=0;$i -lt 3;$i++){$cy=.28+.144*$i;[void](Line ("Released_Software_Tick"+$i) @(9.602,$cy,9.638,($cy+.030),9.698,($cy-.042)) $false "39,88,124" .75);[void](Line ("Released_Software_Rule"+$i) @(9.746,$cy,9.914,$cy) $false "121,138,150" .55)}
    [void](Text "Released_Software_Name" "U-B4.9-R1" 10.10 .20 1.30 .25 11.0)
    [void](Text "Released_Software_Description" $(if($Chinese){"软件冻结与复现材料"}else{"Frozen software release"}) 10.07 .50 1.40 .20 $captionSize)

    Model-Cube "Mechanics_Model" $(if($Chinese){"U-B4.4`n力学核心"}else{"U-B4.4`nMechanics core"}) 5.15 .14 1.60 .72 ""
    Update-Text "Mechanics_Model_Label" $(if($Chinese){"U-B4.4`n力学核心"}else{"U-B4.4`nMechanics core"}) 5.32 .31 1.41 .53 $bodySize
    [void](Text "Mechanics_Model_Caption" $(if($Chinese){"经标定的轮载—侧滑边界"}else{"Calibrated load–slip boundary"}) 4.98 .90 1.83 .17 $captionSize)
    Move-Shape ($Page.Shapes.ItemU("Action_Selection_Panel")) 4.24 1.72 7.14 1.77
    Update-Text "Method_Title" $(if($Chinese){"2  力学引导的任务与运动规划"}else{"2  Mechanics-guided task and motion planning"}) 4.32 1.24 3.90 .25 12.0
    Update-Text "Method_Subtitle" $(if($Chinese){"顺序、停车位、路线和速度共同筛选"}else{"Screen task, parking, route and speed candidates"}) 4.32 1.51 3.90 .17 $captionSize
    Update-Box "Task_Parking_Candidates" $(if($Chinese){"任务与停车位`n候选集合"}else{"Task and parking`ncandidates"}) 2.65 2.09 1.50 .70 $bodySize
    Update-Box "Geometry_IK" $(if($Chinese){"几何与逆运动学`n可行性"}else{"Geometry / IK`nfeasibility"}) 4.40 2.09 1.35 .70 $bodySize
    Update-Box "Robust_Connection" $(if($Chinese){"量化鲁棒的`n起点连接"}else{"Quantization-robust`nstart connection"}) 6.00 2.09 1.42 .70 $bodySize
    Update-Box "Mechanics_Prediction" $(if($Chinese){"轮载与侧滑预测`n及速度搜索"}else{"Load / slip prediction`nand speed search"}) 7.67 2.09 1.65 .70 $bodySize
    Update-Box "Model_Validity" $(if($Chinese){"不确定性与`n适用域验证"}else{"Uncertainty +`nvalidity check"}) 9.57 2.09 1.57 .70 $bodySize
    Update-Box "Verified_Action" $(if($Chinese){"已验证的路线与速度"}else{"Verified route and speed"}) 7.67 2.96 2.21 .46 $bodySize
    Update-Text "Rejected_Candidate_Caption" $(if($Chinese){"不通过：换候选或速度"}else{"reject / revise"}) 9.58 1.88 1.62 .17 $captionSize
    Update-Text "Admissible_Action_Caption" $(if($Chinese){"通过"}else{"admissible"}) 10.42 2.89 .77 .19 $captionSize
    $enclosure=$Page.Shapes.ItemU("Execution_Recovery_Enclosure")
    Move-Shape $enclosure .32 3.66 11.08 2.80
    Set-Cell $enclosure "LineWeight" "1.4 pt"
    Move-Shape ($Page.Shapes.ItemU("Loop_Title_White")) 4.98 3.51 3.60 .30
    Update-Text "Loop_Title" $(if($Chinese){"3  执行、验证与恢复"}else{"3  Execution, verification and recovery"}) 5.03 3.52 3.50 .28 12.0
    Update-Box "Action_Execution" $(if($Chinese){"执行动作`n导航·抓取`n运输·放置"}else{"Execute action`nNavigate / manipulate"}) 2.75 4.28 1.55 .72 $bodySize
    Move-Shape ($Page.Shapes.ItemU("Feedback_Packet")) 4.98 4.14 1.93 1.00
    Move-Shape ($Page.Shapes.ItemU("Feedback_Packet_Header")) 4.98 4.14 1.93 .31
    Update-Text "Feedback_Header" $(if($Chinese){"执行反馈"}else{"Execution feedback"}) 5.04 4.16 1.81 .27 $bodySize
    Update-Text "Feedback_Contents" $(if($Chinese){"轮载与侧滑`n接触与载荷`n观测有效性"}else{"Wheel load / slip`nContact / payload`nObservation validity"}) 5.06 4.49 1.77 .61 $bodySize
    Move-Shape ($Page.Shapes.ItemU("Verification_Diamond")) 7.47 4.03 1.65 1.22
    Update-Text "Verification_Diamond_Text" $(if($Chinese){"动作通过`n后置验证？"}else{"Action`nverified?"}) 7.77 4.29 1.06 .66 $bodySize
    Update-Text "Yes_Label" $(if($Chinese){"是"}else{"yes"}) 9.23 4.30 .40 .23 $captionSize
    Update-Text "No_Label" $(if($Chinese){"否"}else{"no"}) 8.35 5.27 .34 .23 $captionSize
    Update-Box "Next_Target_Complete" $(if($Chinese){"下个目标`n或完成任务"}else{"Next target /`ncomplete"}) 9.89 4.32 1.20 .64 $bodySize
    Update-Box "Bounded_Recovery" $(if($Chinese){"有界恢复`n减速·换路·重新观测"}else{"Bounded recovery`nSlow down / replan`nReobserve / retry"}) 7.40 5.60 1.80 .62 $bodySize
    Update-Box "State_Constraint_Update" $(if($Chinese){"更新状态`n与规划约束"}else{"Update state`nand constraints"}) 4.94 5.60 1.78 .62 $bodySize
    Update-Box "Safe_Stop" $(if($Chinese){"安全停止"}else{"Safe stop"}) 10.04 5.68 1.05 .46 $bodySize
    Update-Text "Exhausted_Label" $(if($Chinese){"候选耗尽"}else{"exhausted"}) 9.23 5.55 .80 .20 $captionSize
    Update-Text "Plant_Caption" $(if($Chinese){"MuJoCo 移动操作平台"}else{"MuJoCo mobile manipulation"}) .50 6.17 2.84 .22 $captionSize
    Update-Text "Next_Target_Return_Caption" $(if($Chinese){"仍有未完成目标"}else{"targets remain"}) 11.28 2.88 1.00 .16 $captionSize
    Update-Text "Version_Footnote" $(if($Chinese){"版本关系：U-B4.4 力学模型 → U-B4.9 完整闭环 → U-B4.9-R1 软件发布。"}else{"U-B4.4: mechanics → U-B4.9: closed-loop system → U-B4.9-R1: software release."}) .45 6.58 10.98 .18 $captionSize
    Update-Text "Scope_Footnote" $(if($Chinese){"验证条件：MuJoCo；真值降级观测；辅助运输。"}else{"Validation scope: MuJoCo; truth-based fallback observations; assisted carry."}) .45 6.79 10.98 .16 8.5

    # One forward planning row makes the paper's decision logic explicit.
    [void](Line "Evidence_To_Candidate" @(2.40,2.44,2.65,2.44) $true)
    [void](Line "Candidate_To_Geometry" @(4.15,2.44,4.40,2.44) $true)
    [void](Line "Geometry_To_Connection" @(5.75,2.44,6.00,2.44) $true)
    [void](Line "Connection_To_Prediction" @(7.42,2.44,7.67,2.44) $true)
    [void](Line "Prediction_To_Bounds" @(9.32,2.44,9.57,2.44) $true)
    [void](Line "Bounds_To_Action" @(10.355,2.79,10.355,3.19,9.88,3.19) $true)
    [void](Line "Mechanics_Model_Link" @(6.75,.50,6.95,.50,6.95,1.10,8.495,1.10,8.495,2.09) $true)
    [void](Line "Rejected_Candidate_Return_Right" @(11.14,2.44,11.35,2.44,11.35,1.84,8.575,1.84))
    $bridge=$Page.DrawArcByThreePoints(8.575,($script:pageHeight-1.84),8.415,($script:pageHeight-1.84),8.495,($script:pageHeight-1.76));$bridge.NameU="Rejected_Candidate_Crossing_Bridge";Format-Shape $bridge "none" "0,0,0" $connectorWeight
    [void](Line "Rejected_Candidate_Return_Left" @(8.415,1.84,3.40,1.84,3.40,2.09) $true)
    [void](Line "Next_Target_Return_Outer" @(11.09,4.64,11.65,4.64,11.65,1.84,11.35,1.84))
    Icon-Circle "Candidate_Return_Junction" 11.35 1.84 .018 "0,0,0" "0,0,0"
    [void](Line "Verified_Action_To_Execution" @(8.775,3.42,8.775,3.95,3.58,3.95,3.58,4.28) $true)
    [void](Line "Execution_To_Feedback" @(4.30,4.64,4.98,4.64) $true)
    [void](Line "Feedback_To_Decision" @(6.91,4.64,7.47,4.64) $true)
    [void](Line "Decision_Yes_To_Next" @(9.12,4.64,9.89,4.64) $true)
    [void](Line "Decision_No_To_Recovery" @(8.30,5.25,8.30,5.60) $true)
    [void](Line "Recovery_To_Update" @(7.40,5.91,6.72,5.91) $true)
    [void](Line "Recovery_Exhausted_To_Stop" @(9.20,5.91,10.04,5.91) $true)
    [void](Line "Constraint_Update_Return_Lower" @(4.94,5.91,4.64,5.91,4.64,4.72))
    $bridgeFeedback=$Page.DrawArcByThreePoints(4.64,($script:pageHeight-4.72),4.64,($script:pageHeight-4.56),4.72,($script:pageHeight-4.64));$bridgeFeedback.NameU="Feedback_Crossing_Bridge";Format-Shape $bridgeFeedback "none" "0,0,0" $connectorWeight
    [void](Line "Constraint_Update_Return_Middle" @(4.64,4.56,4.64,4.03))
    $bridgeAction=$Page.DrawArcByThreePoints(4.64,($script:pageHeight-4.03),4.64,($script:pageHeight-3.87),4.72,($script:pageHeight-3.95));$bridgeAction.NameU="Action_Crossing_Bridge";Format-Shape $bridgeAction "none" "0,0,0" $connectorWeight
    [void](Line "Constraint_Update_To_Candidate" @(4.64,3.87,4.64,3.56,3.40,3.56,3.40,2.79) $true)
    # A short side lead points to the chassis without crossing the larger arm.
    [void](Line "Execution_To_Plant" @(2.75,4.64,2.45,4.64,2.45,5.38,2.02,5.38) $true)

    # Calibrated-response thumbnail remains explicitly schematic.
    [void](Rect "Model_Curve_Thumbnail" 7.20 .14 1.55 .72 "255,255,255" "99,119,133" .65)
    [void](Line "Load_Axes" @(7.32,.33,7.32,.75,7.85,.75) $false "111,128,141" .45)
    [void](Line "Load_Curve" @(7.33,.42,7.47,.46,7.62,.53,7.83,.72) $false "39,88,124" .85)
    [void](Line "Slip_Axes" @(8.03,.33,8.03,.75,8.60,.75) $false "111,128,141" .45)
    [void](Line "Slip_Curve" @(8.04,.72,8.22,.69,8.40,.55,8.59,.37) $false "178,99,93" .85)
    [void](Text "Load_Curve_Label" $(if($Chinese){"轮载"}else{"load"}) 7.43 .16 .35 .16 8.5)
    [void](Text "Slip_Curve_Label" $(if($Chinese){"侧滑"}else{"slip"}) 8.15 .16 .35 .16 8.5)
    [void](Text "Model_Curve_Schematic_Label" $(if($Chinese){"模型响应示意"}else{"Model response (schematic)"}) 7.10 .90 1.75 .17 $captionSize)
    Robot-Scene .62 4.79 2.50

    foreach($name in @("Task_Parking_Candidates","Geometry_IK","Robust_Connection","Mechanics_Prediction","Model_Validity","Verified_Action","Action_Execution","Feedback_Packet","Feedback_Packet_Header","Verification_Diamond","Next_Target_Complete","Bounded_Recovery","State_Constraint_Update","Safe_Stop","Input_Label_0","Input_Label_1","Input_Label_2","Input_Label_3")){
        Set-Cell ($Page.Shapes.ItemU($name)) "LineWeight" ".85 pt"
    }
}

function Edge-Label([string]$Name,[string]$Value,[double]$X,[double]$Y,[double]$W,[double]$H,[string]$Color="0,0,0",[double]$Size=9.0) {
    $s=Text $Name $Value $X $Y $W $H $Size $false $Color
    # A small white knockout is a standard edge label, not text over a line.
    Set-Cell $s "FillPattern" "1"
    Set-Cell $s "FillForegnd" "RGB(255,255,255)"
    return $s
}

function ClosedLoop-Bridge([string]$Name,[double]$X,[double]$Y,[string]$Direction,[string]$Color="0,0,0",[bool]$Dashed=$false) {
    $r=.07
    switch($Direction) {
        "right" {$points=@($X,($Y+$r),$X,($Y-$r),($X+$r),$Y)}
        "left"  {$points=@($X,($Y+$r),$X,($Y-$r),($X-$r),$Y)}
        "down"  {$points=@(($X-$r),$Y,($X+$r),$Y,$X,($Y+$r))}
        default {$points=@(($X-$r),$Y,($X+$r),$Y,$X,($Y-$r))}
    }
    $s=$script:page.DrawArcByThreePoints($points[0],($script:pageHeight-$points[1]),$points[2],($script:pageHeight-$points[3]),$points[4],($script:pageHeight-$points[5]))
    $s.NameU=$Name;Format-Shape $s "none" $Color .85
    if($Dashed){Set-Cell $s "LinePattern" "2"}
}

function Complete-ClosedLoopPage($Page,[bool]$Chinese) {
    $script:page=$Page;$script:font=$(if($Chinese){"SimSun"}else{"Times New Roman"})
    $blue="39,88,124";$body=10.5
    # Remove only replaced connectors. All original page identities, node
    # shapes and scene-derived vehicle geometry remain native and editable.
    $replace=@("Constraint_Update_","Feedback_Crossing_Bridge","Action_Crossing_Bridge","Execution_To_Feedback","Execution_To_Plant","Verified_Action_To_Execution","Recovery_To_Update","Recovery_Exhausted_To_Stop","Decision_Yes_To_Next","Next_Target_Return_Outer","Refined_State_Representation")
    for($i=$Page.Shapes.Count;$i -ge 1;$i--){
        $s=$Page.Shapes.Item($i)
        foreach($prefix in $replace){if($s.NameU.StartsWith($prefix,[StringComparison]::Ordinal)){$s.Delete();break}}
    }
    Move-Shape ($Page.Shapes.ItemU("Loop_Title_White")) .48 3.51 2.80 .30
    Update-Text "Loop_Title" $(if($Chinese){"3  执行反馈与恢复"}else{"3  Execution feedback and recovery"}) .53 3.52 2.70 .28 12.0
    Update-Box "Verified_Action" $(if($Chinese){"已验证的路线与速度`n轮载/侧滑预测边界"}else{"Verified route and speed`nPredicted load / slip bounds"}) 7.67 2.96 2.21 .46 $body
    Update-Box "Action_Execution" $(if($Chinese){"执行动作`n导航·抓取/试抬`n运输·放置"}else{"Execute action`nNavigate / grasp`nTest-lift / carry / place"}) 2.75 4.21 1.55 .70 $body
    Update-Text "Feedback_Header" $(if($Chinese){"在线监测与验证"}else{"Online monitoring / checks"}) 5.04 4.16 1.81 .27 $body
    Update-Text "Feedback_Contents" $(if($Chinese){"轮载/侧滑与预测比较`n接触·载荷·观测有效性`n抓取/到位/放置结果"}else{"Load / slip vs bounds`nContact / payload / sensing`nGrasp / arrival / placement"}) 5.06 4.49 1.77 .61 $body
    Update-Text "Verification_Diamond_Text" $(if($Chinese){"搬运完成且`n状态有效？"}else{"Transfer done`nand valid?"}) 7.77 4.29 1.06 .66 $body
    Update-Text "No_Label" $(if($Chinese){"否"}else{"no"}) 7.88 5.40 .30 .18 9.0
    Update-Box "Next_Target_Complete" $(if($Chinese){"标记目标完成`n刷新场景"}else{"Mark target done`nRefresh scene"}) 9.82 4.25 1.38 .70 $body
    Update-Box "Bounded_Recovery" $(if($Chinese){"停车与有界恢复`n换路/停车位/落点`n复观/重抓"}else{"Stop and bounded recovery`nRoute / parking / drop slot`nReobserve / retry grasp"}) 7.35 5.60 2.00 .62 $body
    Update-Box "State_Constraint_Update" $(if($Chinese){"更新状态与约束`n保留反馈限速"}else{"Update state / constraints`nRetain feedback limits"}) 5.20 5.60 1.52 .62 $body
    Update-Box "Safe_Stop" $(if($Chinese){"安全停止`n记录原因"}else{"Stop safely`nLog cause"}) 10.04 5.68 1.05 .46 $body
    Update-Text "Exhausted_Label" $(if($Chinese){"重试`n耗尽"}else{"retry`nlimit"}) 9.36 5.51 .28 .34 8.5
    Update-Text "Rejected_Candidate_Caption" $(if($Chinese){"筛选失败：换候选"}else{"any check fails: revise"}) 9.58 1.88 1.62 .17 9.0
    Update-Text "Scope_Footnote" $(if($Chinese){"验证条件：MuJoCo 实测反馈；真值降级观测；试抬后辅助运输。"}else{"Scope: MuJoCo feedback; truth-based fallback observations; assisted carry after test lift."}) .45 6.79 10.98 .16 8.5

    # All screening stages can reject, not just the final mechanics gate.
    foreach($x in @(5.075,6.71,9.05)){
        [void](Line ("ClosedLoop_CheckReject_"+$x) @($x,2.09,$x,1.84))
        Icon-Circle ("ClosedLoop_CheckRejectJoin_"+$x) $x 1.84 .016 "0,0,0" "0,0,0"
    }
    # Route prediction is a reference input to runtime comparison, not an
    # online model-learning arrow or a command to the physical platform.
    [void](Line "ClosedLoop_Prediction_Upper" @(7.67,3.19,7.15,3.19,7.15,3.88) $false $blue .85 $true)
    ClosedLoop-Bridge "ClosedLoop_Prediction_ActionBridge" 7.15 3.95 "right" $blue $true
    [void](Line "ClosedLoop_Prediction_To_Monitor" @(7.15,4.02,7.15,4.25,6.91,4.25) $true $blue .85 $true)
    [void](Text "ClosedLoop_Prediction_Label" $(if($Chinese){"预测边界"}else{"Predicted bounds"}) 7.48 3.70 1.12 .17 9.0 $false $blue)

    # Controller stage outcomes and MuJoCo measurements are separate inputs.
    [void](Line "Verified_Action_To_Execution" @(8.775,3.42,8.775,3.95,3.58,3.95,3.58,4.21) $true)
    [void](Line "ClosedLoop_Stage_Result_To_Monitor" @(4.30,4.56,4.98,4.56) $true)
    [void](Text "ClosedLoop_Verification_Timing" $(if($Chinese){"结束时"}else{"at end"}) 6.94 4.42 .38 .17 8.0)
    [void](Line "Execution_To_Plant" @(2.75,4.56,2.45,4.56,2.45,5.38,2.02,5.38) $true)
    [void](Line "ClosedLoop_Plant_Measurement_Route" @(1.94,5.44,2.05,5.44,2.05,6.08,4.75,6.08,4.75,4.98) $false $blue .85 $true)
    [void](Line "ClosedLoop_Plant_To_Monitor" @(4.75,4.98,4.98,4.98) $true $blue .85 $true)
    [void](Edge-Label "ClosedLoop_Measurement_Label" $(if($Chinese){"MuJoCo 实测"}else{"MuJoCo measurements"}) 2.80 5.98 1.75 .18 $blue)

    # Local speed feedback continues execution; it does not force a new task
    # search at every correction. The minimum-speed failure takes the stop
    # recovery branch instead. Safe-route recovery can restore speed gradually.
    [void](Box "ClosedLoop_Speed_Adjustment" $(if($Chinese){"调整执行速度`n持续限速"}else{"Adjust speed`nPersist limits"}) 3.20 5.15 1.10 .50 $body "220,234,246")
    [void](Line "ClosedLoop_Speed_Feedback_Right" @(5.40,5.14,5.40,5.40,4.82,5.40) $false $blue)
    ClosedLoop-Bridge "ClosedLoop_Speed_MeasurementBridge" 4.75 5.40 "up" $blue
    [void](Line "ClosedLoop_Monitor_To_Speed" @(4.68,5.40,4.30,5.40) $true $blue)
    [void](Line "ClosedLoop_Speed_To_Execution" @(3.75,5.15,3.75,4.91) $true $blue)
    [void](Edge-Label "ClosedLoop_Speed_Label" $(if($Chinese){"失配→降速"}else{"mismatch: slow"}) 4.92 5.30 .90 .20 $blue)

    # Persistent mismatch at minimum speed, payload loss or invalid control
    # observations stop the ongoing action and enter task-level recovery.
    [void](Line "ClosedLoop_Runtime_Abort_Left" @(6.20,5.14,6.20,5.46,6.41,5.46) $false $blue)
    ClosedLoop-Bridge "ClosedLoop_Runtime_StateBridge" 6.48 5.46 "down" $blue
    [void](Line "ClosedLoop_Runtime_To_Recovery" @(6.55,5.46,7.65,5.46,7.65,5.60) $true $blue)
    [void](Edge-Label "ClosedLoop_Runtime_Abort_Label" $(if($Chinese){"需停机恢复"}else{"abort / recover"}) 6.72 5.36 .80 .20 $blue 8.5)
    [void](Line "Recovery_To_Update" @(7.35,5.91,6.72,5.91) $true)
    [void](Line "Recovery_Exhausted_To_Stop" @(9.35,5.91,10.04,5.91) $true)

    # A recovered candidate re-enters the identical full screening chain.
    [void](Line "ClosedLoop_Update_Return_Lower" @(6.48,5.60,6.48,5.24,7.40,5.24,7.40,4.71))
    ClosedLoop-Bridge "ClosedLoop_Update_FeedbackBridge" 7.40 4.64 "left"
    [void](Line "ClosedLoop_Update_Return_Middle" @(7.40,4.57,7.40,4.02))
    ClosedLoop-Bridge "ClosedLoop_Update_ActionBridge" 7.40 3.95 "left"
    [void](Line "ClosedLoop_Update_Return_UpperRight" @(7.40,3.88,7.40,3.56,7.22,3.56))
    ClosedLoop-Bridge "ClosedLoop_Update_PredictionBridge" 7.15 3.56 "up"
    [void](Line "ClosedLoop_Update_To_Candidates" @(7.08,3.56,3.40,3.56,3.40,2.79) $true)
    [void](Edge-Label "ClosedLoop_Revalidate_Label" $(if($Chinese){"保持限速，重新完整复验"}else{"Retain limits; repeat all checks"}) 4.65 3.59 2.20 .18 "0,0,0" 9.0)

    # No-action recovery is not evidence of mechanics unsafety: geometry,
    # parking, reachability, occupancy and search budget can all be causes.
    [void](Box "ClosedLoop_NoAction_Recovery" $(if($Chinese){"无动作：有界任务恢复`n换停车位/备用落点"}else{"Bounded no-action recovery`nParking / drop alternatives"}) 4.40 2.97 2.10 .48 $body "248,226,223")
    [void](Line "ClosedLoop_NoAction_To_Recovery" @(3.80,2.79,3.80,3.21,4.40,3.21) $true)
    [void](Text "ClosedLoop_NoAction_Label" $(if($Chinese){"无动作"}else{"no action"}) 3.83 2.97 .54 .18 8.5)
    [void](Line "ClosedLoop_Task_Recovery_To_Checks" @(5.45,3.45,5.45,3.56))
    Icon-Circle "ClosedLoop_Task_Recovery_Join" 5.45 3.56 .016 "0,0,0" "0,0,0"
    [void](Line "ClosedLoop_Task_Exhaustion_Upper" @(6.50,3.21,6.73,3.21,6.73,2.88,9.98,2.88,9.98,3.12))
    ClosedLoop-Bridge "ClosedLoop_Task_BoundsBridge" 9.98 3.19 "right"
    [void](Line "ClosedLoop_Task_Exhaustion_Middle" @(9.98,3.26,9.98,3.70,9.65,3.70,9.65,4.57))
    ClosedLoop-Bridge "ClosedLoop_Task_YesBridge" 9.65 4.64 "right"
    [void](Line "ClosedLoop_Task_Exhaustion_StopBus" @(9.65,4.71,9.65,5.91))
    [void](Edge-Label "ClosedLoop_Task_Exhaustion_Label" $(if($Chinese){"耗尽/超时"}else{"exhausted / timeout"}) 7.45 2.80 1.55 .15 "0,0,0" 8.0)

    # Numerical faults are latched stops, never ordinary retry requests.
    [void](Line "ClosedLoop_Numerical_Upper" @(6.91,4.95,7.15,4.95,7.15,5.17))
    ClosedLoop-Bridge "ClosedLoop_Numerical_StateBridge" 7.15 5.24 "right"
    [void](Line "ClosedLoop_Numerical_Middle" @(7.15,5.31,7.15,5.32,8.23,5.32))
    ClosedLoop-Bridge "ClosedLoop_Numerical_NoBridge" 8.30 5.32 "down"
    [void](Line "ClosedLoop_Numerical_StopBus" @(8.37,5.32,9.65,5.32))
    Icon-Circle "ClosedLoop_Numerical_StopJoin" 9.65 5.32 .016 "0,0,0" "0,0,0"
    Icon-Circle "ClosedLoop_Task_StopJoin" 9.65 5.91 .016 "0,0,0" "0,0,0"
    [void](Text "ClosedLoop_Numerical_Label" $(if($Chinese){"数值异常：停止执行"}else{"numerical fault: halt"}) 9.72 5.08 1.46 .19 9.0)

    [void](Line "Decision_Yes_To_Next" @(9.12,4.64,9.82,4.64) $true)
    [void](Line "Next_Target_Return_Outer" @(11.20,4.64,11.65,4.64,11.65,1.84,11.35,1.84))
    [void](Box "ClosedLoop_Task_Complete" $(if($Chinese){"任务完成"}else{"Task complete"}) 9.89 3.78 1.20 .30 $body "239,239,239")
    [void](Line "ClosedLoop_AllDone_To_End" @(10.51,4.25,10.51,4.08) $true)
    [void](Text "ClosedLoop_AllDone_Label" $(if($Chinese){"全部完成"}else{"all done"}) 10.65 4.06 .65 .18 9.0)

    # Explain the information/action distinction without inventing sensors.
    $legendValues=if($Chinese){@("任务与规划","执行反馈","实测/预测参考")}else{@("Task / planning","Execution feedback","Measures / prediction")}
    for($k=0;$k -lt 3;$k++){
        $cy=.30+.24*$k
        [void](Line ("ClosedLoop_Legend_Line"+$k) @(3.12,$cy,3.48,$cy) $false $(if($k -eq 0){"0,0,0"}else{$blue}) .85 ($k -eq 2))
        [void](Text ("ClosedLoop_Legend_Text"+$k) $legendValues[$k] 3.58 ($cy-.10) 1.40 .20 8.5)
    }
}

$visioApp = New-Object -ComObject Visio.InvisibleApp
try {
    $visioApp.AlertResponse = 7
    $visioApp.ScreenUpdating = $false
    $previousRasterColor = $visioApp.Settings.RasterExportColorFormat
    $previousTransparency = $visioApp.Settings.RasterExportUseTransparencyColor
    $visioApp.Settings.RasterExportColorFormat = 3
    $visioApp.Settings.RasterExportUseTransparencyColor = $false
    $diagramFile = Join-Path $outputRoot "proposed_ub4_method_visio.vsdx"
    $editingExisting = Test-Path -LiteralPath $diagramFile
    if ($editingExisting) {
        # Edit the existing document and keep its page IDs and unrelated shapes.
        $document = $visioApp.Documents.Open($diagramFile)
    } else {
        $document = $visioApp.Documents.Add("")
        $blank = $document.Pages.Item(1)
        Draw-Diagram "EN"
        Draw-Diagram "CN"
        [void]$blank.Delete(1)
    }
    foreach ($existingPage in $document.Pages) {
        $isChinese = $existingPage.Name -eq "中文流程图"
        Refine-ExistingPage $existingPage $isChinese
        Complete-ClosedLoopPage $existingPage $isChinese
        $suffix = $(if ($isChinese) { "_zh" } else { "" })
        [void]$existingPage.Export((Join-Path $outputRoot ("proposed_ub4_method_visio" + $suffix + ".svg")))
        [void]$existingPage.Export((Join-Path $outputRoot ("proposed_ub4_method_visio" + $suffix + ".png")))
    }
    if ($editingExisting) { [void]$document.Save() }
    else { [void]$document.SaveAs($diagramFile) }
    [pscustomobject]@{
        output = $diagramFile
        edited_existing_document = $editingExisting
        pages = $document.Pages.Count
        english_shapes = $document.Pages.Item(1).Shapes.Count
        chinese_shapes = $document.Pages.Item(2).Shapes.Count
        renderer = "Microsoft Visio " + $visioApp.Version
    } | ConvertTo-Json
    [void]$document.Close()
}
finally {
    if ($null -ne $previousRasterColor) { $visioApp.Settings.RasterExportColorFormat = $previousRasterColor }
    if ($null -ne $previousTransparency) { $visioApp.Settings.RasterExportUseTransparencyColor = $previousTransparency }
    $visioApp.Quit()
    [Runtime.InteropServices.Marshal]::ReleaseComObject($visioApp) | Out-Null
}

# Render the Visio SVG in the installed browser to avoid one-pixel color
# fringes in Visio's native PNG export. Geometry remains native in the VSDX.
if (-not $KeepVisioRaster) {
    $edgeExecutable = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
    if (Test-Path -LiteralPath $edgeExecutable) {
        foreach ($suffix in @("", "_zh")) {
            $svgFile = Join-Path $outputRoot ("proposed_ub4_method_visio" + $suffix + ".svg")
            $pngFile = [IO.Path]::ChangeExtension($svgFile, ".png")
            $renderProfile = Join-Path $env:TEMP ("ub4_visio_render_" + [Guid]::NewGuid().ToString("N"))
            New-Item -ItemType Directory -Path $renderProfile | Out-Null
            $arguments = @(
                "--headless=new", "--disable-gpu", "--disable-background-networking",
                "--disable-extensions", "--no-first-run", "--hide-scrollbars",
                "--force-device-scale-factor=2", "--window-size=1143,672",
                ('--user-data-dir="' + $renderProfile + '"'),
                ('--screenshot="' + $pngFile + '"'),
                ('"' + ([Uri]$svgFile).AbsoluteUri + '"')
            )
            $browserProcess = Start-Process -FilePath $edgeExecutable -ArgumentList $arguments -WindowStyle Hidden -Wait -PassThru
            if ($browserProcess.ExitCode -ne 0 -or -not (Test-Path -LiteralPath $pngFile)) {
                throw "Browser SVG rendering failed for $svgFile"
            }
            $resolvedProfile = (Resolve-Path -LiteralPath $renderProfile).Path
            $expectedTempRoot = [IO.Path]::GetFullPath($env:TEMP).TrimEnd([IO.Path]::DirectorySeparatorChar)
            if (-not $resolvedProfile.StartsWith($expectedTempRoot + [IO.Path]::DirectorySeparatorChar, [StringComparison]::OrdinalIgnoreCase) -or
                -not ([IO.Path]::GetFileName($resolvedProfile).StartsWith("ub4_visio_render_"))) {
                throw "Refusing to remove an unexpected render-profile path."
            }
            Remove-Item -LiteralPath $resolvedProfile -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}
