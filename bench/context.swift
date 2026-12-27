import AppKit
import Foundation
let args=CommandLine.arguments
let w=1152, h=1080, pad=32, side=240, dx=253, dy=267, x0=122, y0=187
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
label("INKBATCH     /     VESUVIUS CHALLENGE     /     DECEMBER 2026",pad,21,14,acc,true)
label("Identical ink predictions with 71% fewer model calls",pad,45,34,dark,true)
label("82 regions on three scrolls. Separate requests used 227 calls. One batch per scroll used 66, with zero pixel differences.",pad,94,17,sub)
let groups=["Ink labels","Tight crops","Separate requests","InkBatch"]
let captions=["Grey is unlabelled","Local context only","Full tile context","Shared tile context"]
for j in 0..<4{
 label(groups[j],x0+j*dx,130,18,j==3 ? acc : dark,true)
 label(captions[j],x0+j*dx,155,14,sub)
}
let ids=["0814","0139","1667"],calls=["54 → 14","60 → 20","113 → 32"]
for r in 0..<3{
 let y=y0+r*dy
 label("PHerc.",pad-7,y+6,14,sub,true);label(ids[r],pad-7,y+28,24,dark,true)
 label("Calls",pad-7,y+80,14,sub)
 label(calls[r],pad-7,y+100,16,acc,true)
 for j in 0..<4{
  let data=try Data(contentsOf:URL(fileURLWithPath:args[1]+"/"+String(r)+"-"+String(j)+".gray"))
  precondition(data.count==65536)
  let image=CGImage(width:256,height:256,bitsPerComponent:8,bitsPerPixel:8,bytesPerRow:256,space:CGColorSpaceCreateDeviceGray(),bitmapInfo:CGBitmapInfo(rawValue:0),provider:CGDataProvider(data:data as CFData)!,decode:nil,shouldInterpolate:true,intent:.defaultIntent)!
  let pic=NSImage(cgImage:image,size:NSSize(width:256,height:256))
  pic.draw(in:NSRect(x:x0+j*dx,y:h-y-side,width:side,height:side),from:.zero,operation:.copy,fraction:1,respectFlipped:false,hints:[.interpolation:NSImageInterpolation.high])
 }
}
rect(pad,986,w-2*pad,1,col(204,213,211))
label("White indicates labelled ink or a higher model score. All predictions use the same 0 to 1 scale.",pad,999,16,dark,true)
label("Each example is a 256 × 256 area selected by validation coverage. The speed comparison uses the two rightmost columns.",pad,1026,15,sub)
label("Source    Vesuvius Challenge CT scans and 9 µm labels    /    Reader v3 INT8    /    Vesuvius Lite CPU",pad,1050,13,acc)
ctx.flushGraphics()
try rep.representation(using:.png,properties:[:])!.write(to:URL(fileURLWithPath:args[2]))
