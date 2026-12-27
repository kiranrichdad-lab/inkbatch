import AppKit
import Foundation
let args=CommandLine.arguments
let w=1232, h=1156, pad=36, side=256, dx=272, dy=280, x0=122, y0=214
let rep=NSBitmapImageRep(bitmapDataPlanes:nil,pixelsWide:w*2,pixelsHigh:h*2,bitsPerSample:8,samplesPerPixel:4,hasAlpha:true,isPlanar:false,colorSpaceName:.deviceRGB,bytesPerRow:0,bitsPerPixel:0)!
rep.size=NSSize(width:w,height:h)
let ctx=NSGraphicsContext(bitmapImageRep:rep)!
NSGraphicsContext.current=ctx
func col(_ a:Int,_ b:Int,_ c:Int)->NSColor{NSColor(srgbRed:CGFloat(a)/255,green:CGFloat(b)/255,blue:CGFloat(c)/255,alpha:1)}
let bg=col(250,249,245),dark=col(20,39,44),sub=col(56,78,82),acc=col(0,109,95)
func rect(_ x:Int,_ y:Int,_ ww:Int,_ hh:Int,_ c:NSColor){c.setFill();NSRect(x:x,y:h-y-hh,width:ww,height:hh).fill()}
func label(_ s:String,_ x:Int,_ y:Int,_ size:Int,_ c:NSColor,_ bold:Bool=false){
 let f=NSFont.systemFont(ofSize:CGFloat(size),weight:bold ? .semibold : .regular)
 (s as NSString).draw(at:NSPoint(x:x,y:h-y-Int(ceil(CGFloat(size)*1.24))),withAttributes:[.font:f,.foregroundColor:c])
}
rect(0,0,w,h,bg)
label("INKBATCH     /     THREE PUBLIC SCROLL SURFACES     /     CONTROLLED INPUT LOSS",pad,22,14,acc,true)
label("Which predictions survive a missing scan block?",pad,44,36,dark,true)
label("In each 256 × 256 view the top-left quarter was withheld, then restored. Orange marks decisions that changed at the 0.5 cutoff.",pad,97,17,sub)
let titles=["Zero-filled input","Hide affected pixels","InkBatch bounds","Restored input"]
let descriptions=["Changes shown in orange","Every exposed tile masked","Only uncertain calls hidden","Original model decisions"]
for j in 0..<4 {
 label(titles[j],x0+j*dx,146,19,j==2 ? acc : dark,true)
 label(descriptions[j],x0+j*dx,174,15,sub)
}
let ids=["0814","0139","1667"]
let pal:[[UInt8]]=[[12,36,43],[247,243,220],[147,173,186],[255,111,50]]
let fmt=NumberFormatter();fmt.numberStyle = .decimal;fmt.locale=Locale(identifier:"en_US")
func num(_ n:Int)->String {fmt.string(from:NSNumber(value:n))!}
for k in 0..<3 {
 let y=y0+k*dy
 let stem=args[1]+"/plot-"+String(k)
 let cells=[UInt8](try Data(contentsOf:URL(fileURLWithPath:stem+".bin")))
 precondition(cells.count==4*65536)
 let counts=try String(contentsOfFile:stem+".txt",encoding:.utf8).split(separator:" ").map{Int($0)!}
 label("PHerc.",pad-5,y+3,15,sub,true)
 label(ids[k],pad-5,y+23,25,dark,true)
 label("Changed",pad-5,y+82,14,sub)
 label(num(counts[2]),pad-5,y+101,17,dark,true)
 label("Retained",pad-5,y+151,14,sub)
 label("extra",pad-5,y+169,14,sub)
 label("+"+num(counts[1]-counts[0]),pad-5,y+190,16,acc,true)
 for j in 0..<4 {
  var bytes=[UInt8]();bytes.reserveCapacity(65536*3)
  for p in 0..<65536 {bytes.append(contentsOf:pal[Int(cells[j*65536+p])])}
  let image=CGImage(width:256,height:256,bitsPerComponent:8,bitsPerPixel:24,bytesPerRow:768,space:CGColorSpace(name:CGColorSpace.sRGB)!,bitmapInfo:CGBitmapInfo(rawValue:0),provider:CGDataProvider(data:Data(bytes) as CFData)!,decode:nil,shouldInterpolate:false,intent:.defaultIntent)!
  let pic=NSImage(cgImage:image,size:NSSize(width:256,height:256))
  pic.draw(in:NSRect(x:x0+j*dx,y:h-y-side,width:side,height:side),from:.zero,operation:.copy,fraction:1,respectFlipped:false,hints:[.interpolation:NSImageInterpolation.none])
 }
}
let words=["Below 0.5","At or above 0.5","Undecided","Changed after restoration"]
for (j,x) in [36,220,459,663].enumerated(){
 let c=pal[j];rect(x-1,1059,20,20,col(180,186,184));rect(x,1060,18,18,col(Int(c[0]),Int(c[1]),Int(c[2])))
 label(words[j],x+29,1058,16,dark,true)
}
label("Counts apply to the displayed views only. Extra decisions are relative to hiding every exposed pixel. No new text is claimed.",pad,1092,16,sub)
label("Vesuvius Challenge CT data    /    Reader v3 INT8    /    Views selected by validation coverage    /    CC BY-NC 4.0",pad,1123,14,acc)
ctx.flushGraphics()
try rep.representation(using:.png,properties:[:])!.write(to:URL(fileURLWithPath:args[2]))
