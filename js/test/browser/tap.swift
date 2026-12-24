// One click of the mouse in the middle of the Simulator's window. For the telephone it is the touch of a finger.
import CoreGraphics
import Foundation

let windows = CGWindowListCopyWindowInfo(.optionOnScreenOnly, kCGNullWindowID) as? [[String: Any]] ?? []
let frames = windows
  .filter { $0[kCGWindowOwnerName as String] as? String == "Simulator" && $0[kCGWindowLayer as String] as? Int == 0 }
  .compactMap { $0[kCGWindowBounds as String] as? NSDictionary }
  .compactMap { CGRect(dictionaryRepresentation: $0 as CFDictionary) }
guard let frame = frames.max(by: { $0.height < $1.height }) else {
  let owners = Set(windows.compactMap { $0[kCGWindowOwnerName as String] as? String })
  print("The Simulator has no window. Those who have one: \(owners.sorted().joined(separator: ", "))")
  exit(0)
}
let place = CGPoint(x: frame.midX, y: frame.midY)
for type in [CGEventType.mouseMoved, .leftMouseDown, .leftMouseUp] {
  CGEvent(mouseEventSource: nil, mouseType: type, mouseCursorPosition: place, mouseButton: .left)?.post(tap: .cghidEventTap)
  usleep(60_000)
}
print("A click at \(place) in the window \(frame), \(CGPreflightPostEventAccess() ? "allowed" : "not allowed")")
