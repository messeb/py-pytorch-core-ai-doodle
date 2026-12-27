import SwiftUI

@main
struct DoodleApp: App {
    var body: some Scene {
        WindowGroup {
            ContentView()
                #if os(macOS)
                .frame(minWidth: 360, minHeight: 560)
                #endif
        }
        #if os(macOS)
        .defaultSize(width: 480, height: 760)
        #endif
    }
}
