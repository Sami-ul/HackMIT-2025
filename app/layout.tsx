import './globals.css'

export const metadata = {
  title: 'Venture Thesis Map',
  description: 'Market mapping workspace for venture thesis research',
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  )
}
