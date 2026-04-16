import { ChakraProvider, Box, Container } from '@chakra-ui/react'
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom'
import Navbar from './components/Navbar'
import TextQueryPage from './pages/TextQueryPage'
import ImageQueryPage from './pages/ImageQueryPage'
import ProductImagePage from './pages/ProductImagePage'

function App() {
  return (
    <ChakraProvider>
      <Router>
        <Box minH="100vh" bg="gray.50">
          <Navbar />
          <Container maxW="container.xl" py={8}>
            <Routes>
              <Route path="/" element={<TextQueryPage />} />
              <Route path="/image-query" element={<ImageQueryPage />} />
              <Route path="/product-image" element={<ProductImagePage />} />
            </Routes>
          </Container>
        </Box>
      </Router>
    </ChakraProvider>
  )
}

export default App 